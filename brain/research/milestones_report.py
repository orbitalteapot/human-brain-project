"""The development report: milestones on a timeline of its life, trajectories with chance
lines, change points and plateaus, development periods compared, and an honest summary.

    python -m brain.research.milestones --root research --report milestones.html
    python -m brain.research.report --milestones --root research --out milestones.html

It sits beside ``report.py``'s development report (which charts every measure field by
date). Here the x-axis is its **age**: whole days since its first day. The summary keeps
apart what was **reached robustly**, what was only **glimpsed**, what is **not yet**, and
what **cannot be computed** from this record (and why). Pseudonymised unless
``identified``; one file, nothing fetched, light and dark, the validated palette and the
chart system of ``_charts.py`` (one axis per chart, a legend for two series or more, a
table view under every chart).
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from . import _charts as c
from .analysis import ResearchData
from .export import pseudonymise
from .milestones import (GLIMPSED, NOT_COMPUTABLE, NOT_YET, REACHED, Assessment, Definitions, Life, Result, assess,
                         load_definitions)
from .report import HALF, _footer, _header, _record_card
from .trajectories import Trajectory

LANE = 30
EXTRA_STYLE = """
.legend .bar { display: inline-block; width: 16px; height: 8px; border-radius: 4px; vertical-align: middle; margin-right: 6px; }
.legend .ring { display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 2px solid var(--s2);
  vertical-align: middle; margin-right: 6px; box-sizing: border-box; }
.legend .diamond { display: inline-block; width: 9px; height: 9px; transform: rotate(45deg); vertical-align: middle;
  margin: 0 8px 0 3px; }
.legend .thin { display: inline-block; width: 16px; height: 0; border-top: 1px solid var(--s1); opacity: .5;
  vertical-align: middle; margin-right: 6px; }
.legend .swatch { display: inline-block; width: 16px; height: 10px; background: var(--s1); opacity: .16;
  vertical-align: middle; margin-right: 6px; }
.legend .dots { display: inline-block; width: 16px; border-top: 2px dotted var(--ink2); vertical-align: middle; margin-right: 6px; }
.summary { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px 20px; margin-top: 14px; }
.reached ul { columns: 2 380px; column-gap: 28px; }
.reached li { break-inside: avoid; }
.statuses h3 { font-size: 14px; margin: 0 0 6px; font-weight: 600; display: flex; gap: 8px; align-items: center; }
.statuses ul { margin: 0; padding-left: 18px; }
.statuses li { margin: 0 0 6px; }
.statuses .count { color: var(--ink2); font-weight: 400; }
.traj { min-width: 0; }
.quote { color: var(--ink2); font-style: italic; }
.notes li { margin-bottom: 4px; }
.cp { font-size: 12px; color: var(--ink2); margin: -10px 0 16px; padding-left: 16px; }
.cp li { margin: 0 0 2px; }
"""


def _age_ticks(span: int, width: int) -> List[float]:
    ticks = c.nice_ticks(0, max(span, 1), max(3, round(7 * width / c.W)))
    return [t for t in ticks if 0 <= t <= max(span, 1) + 1e-9]


def _x_axis(frame: c.Frame, span: int) -> str:
    parts = [f'<line class="axisline" x1="{frame.plot_left:.1f}" x2="{frame.plot_right:.1f}" '
             f'y1="{frame.plot_bottom:.1f}" y2="{frame.plot_bottom:.1f}"/>']
    for value in _age_ticks(span, frame.width):
        x = frame.x(value)
        anchor = "start" if x - frame.plot_left < 24 else "end" if frame.plot_right - x < 24 else "middle"
        label = f"day {int(value)}" if value == 0 else f"{int(value)}"
        parts.append(f'<text x="{x:.1f}" y="{frame.plot_bottom + 16:.1f}" text-anchor="{anchor}">{label}</text>')
    return "".join(parts)


def _when(life: Life, age: Optional[int]) -> str:
    return "" if age is None else f"day {age} ({life.date(age).isoformat()})"


def _fmt(value: Any, digits: int = 3) -> str:
    number = c.finite(value)
    return "–" if number is None else f"{number:.{digits}g}"


def _p(value: Any) -> str:
    number = c.finite(value)
    if number is None:
        return "–"
    return "< 0.0001" if number < 1e-4 else f"{number:.2g}"


# ------------------------------------------------------------------ the timeline
def timeline(results: Sequence[Result], life: Life) -> str:
    """One lane per milestone over its age: held periods as bars, the day reached as a
    diamond, glimpses as rings, lost periods dashed. Hover or focus a mark for what it
    was; the table view lists everything."""
    span = max(life.span, 1)
    frame = c.Frame(height=16 + LANE * len(results) + 30, left=196, top=16)
    frame.x0, frame.x1 = 0.0, float(span)
    parts = [_x_axis(frame, span)]
    for value in _age_ticks(span, frame.width):
        x = frame.x(value)
        parts.append(f'<line class="gridline" x1="{x:.1f}" x2="{x:.1f}" y1="{frame.plot_top:.1f}" '
                     f'y2="{frame.plot_bottom:.1f}"/>')
    rows = []
    for i, r in enumerate(results):
        y = frame.plot_top + i * LANE + LANE / 2
        reached = r.status == REACHED
        parts.append(f'<text x="{frame.plot_left - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" '
                     f'class="{"ink" if reached else ""}">{c.esc(r.short)}</text>')
        if r.status in (NOT_YET, NOT_COMPUTABLE):
            words = "not yet" if r.status == NOT_YET else "can't be computed from this record"
            parts.append(f'<g class="mark" tabindex="0" data-tip="{c.esc(r.title)}\n{c.esc(r.status)}: '
                         f'{c.esc(r.reason)}"><rect class="hit" x="{frame.plot_left:.1f}" y="{y - 11:.1f}" '
                         f'width="240" height="22" fill="transparent"/><text x="{frame.plot_left + 6:.1f}" '
                         f'y="{y + 4:.1f}" font-style="italic">{words}</text></g>')
        for a, b in r.held:
            x0, x1 = frame.x(a), frame.x(span if b is None else b + 1)
            width = max(4.0, x1 - x0)
            tip = f"{r.title}\nheld from {_when(life, a)} to {'now' if b is None else _when(life, b)}"
            parts.append(f'<g class="mark" tabindex="0" data-tip="{c.esc(tip)}"><rect class="hit" x="{x0:.1f}" '
                         f'y="{y - 11:.1f}" width="{width:.1f}" height="22" fill="transparent"/>'
                         f'<rect class="shape" x="{x0:.1f}" y="{y - 4:.1f}" width="{width:.1f}" height="8" rx="4" '
                         f'fill="var(--s1)"/></g>')
        for a, b in r.lost:
            x0, x1 = frame.x(a), frame.x(span if b is None else b + 1)
            tip = f"{r.title}\nlost from {_when(life, a)} to {'now' if b is None else _when(life, b)}"
            parts.append(f'<g class="mark" tabindex="0" data-tip="{c.esc(tip)}"><rect class="hit" x="{x0:.1f}" '
                         f'y="{y - 11:.1f}" width="{max(4.0, x1 - x0):.1f}" height="22" fill="transparent"/>'
                         f'<line class="shape" x1="{x0:.1f}" x2="{x1:.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                         f'stroke="var(--ink2)" stroke-width="2" stroke-dasharray="5 4"/></g>')
        for age in r.glimpses[:60]:
            x = frame.x(age)
            tip = f"{r.title}\nglimpse: {_when(life, age)}" + ("" if reached else f"\n{r.reason}")
            parts.append(f'<g class="mark" tabindex="0" data-tip="{c.esc(tip)}"><circle class="hit" cx="{x:.1f}" '
                         f'cy="{y:.1f}" r="11" fill="transparent"/><circle class="shape" cx="{x:.1f}" cy="{y:.1f}" '
                         f'r="4.5" fill="var(--surface)" stroke="var(--s2)" stroke-width="2"/></g>')
        if reached:
            x = frame.x(r.reached_age)
            tip = (f"{r.title}\nreached {_when(life, r.reached_age)}; confirmed {_when(life, r.confirmed_age)}"
                   + (f"\n{r.statistic_label}: {_fmt(r.statistic)}" if r.statistic is not None else "")
                   + (f" (chance {_fmt(r.chance)})" if r.chance is not None else "")
                   + (f"\ncombined p {_p(r.p)}" if r.p is not None else ""))
            parts.append(f'<g class="mark" tabindex="0" data-tip="{c.esc(tip)}"><circle class="hit" cx="{x:.1f}" '
                         f'cy="{y:.1f}" r="12" fill="transparent"/><path class="shape" d="M{x:.1f},{y - 7:.1f} '
                         f'L{x + 7:.1f},{y:.1f} L{x:.1f},{y + 7:.1f} L{x - 7:.1f},{y:.1f} Z" fill="var(--s1)" '
                         f'stroke="var(--surface)" stroke-width="2"/></g>')
        rows.append([r.title, r.status, _when(life, r.first_seen_age), _when(life, r.reached_age),
                     "; ".join(f"{a}–{'now' if b is None else b}" for a, b in r.held),
                     "; ".join(f"{a}–{'now' if b is None else b}" for a, b in r.lost),
                     ", ".join(str(a) for a in r.glimpses[:20]) + ("…" if len(r.glimpses) > 20 else "")])
    keys = ('<span><span class="bar" style="background:var(--s1)"></span>held (reached robustly)</span>'
            '<span><span class="diamond" style="background:var(--s1)"></span>the day reached</span>'
            '<span><span class="ring"></span>a glimpse (a qualifying day that did not make it robust)</span>'
            '<span><span class="dash"></span>lost again</span>')
    return (f'<figure class="chart"><figcaption><div class="title">Milestones over its life</div>'
            f'<p class="sub">Age in days since its first day ({life.first_day.isoformat()}). Each milestone on its '
            f'own lane, in the order the definitions list them.</p></figcaption><div class="legend">{keys}</div>'
            f'<svg class="plot" viewBox="0 0 {frame.width} {frame.height}" role="img" '
            f'aria-label="Milestones over its life">{"".join(parts)}</svg>'
            + c.table_view(["milestone", "status", "first seen", "reached", "held (ages)", "lost (ages)",
                            "glimpses (ages)"], rows) + "</figure>")


# ------------------------------------------------------------------ a trajectory
def trajectory_chart(item: Trajectory, life: Life, reached: Optional[Result] = None, smooth_days: int = 7,
                     width: int = HALF, height: int = 210) -> str:
    """One trajectory on the age axis: the daily values (thin), the trend (2px) with its
    95% band, the chance line (dotted), change points (numbered dashed lines) and the
    day its milestone was reached (M). A crosshair shows every value at a day."""
    frame_data = item.series
    title = c.esc(item.label)
    if frame_data.empty or not np.isfinite(frame_data["value"].to_numpy(float)).any():
        return (f'<div class="traj"><figure class="chart"><figcaption><div class="title">{title}</div></figcaption>'
                f'<p class="empty">{c.esc(item.note or "No values recorded.")}</p></figure></div>')
    ages = frame_data["age"].to_numpy(float)
    value = frame_data["value"].to_numpy(float)
    trend = frame_data["trend"].to_numpy(float)
    low, high = frame_data["band_lo"].to_numpy(float), frame_data["band_hi"].to_numpy(float)
    chance = frame_data["chance"].to_numpy(float)
    has_chance = bool(np.isfinite(chance).any())
    pool = np.concatenate([value[np.isfinite(value)], low[np.isfinite(low)], high[np.isfinite(high)],
                           chance[np.isfinite(chance)]])
    ticks = c.nice_ticks(float(pool.min()), float(pool.max()), 4)
    refs: List[Tuple[float, str, str]] = []
    for i, point in enumerate(item.change_points):
        refs.append((float(point.age), str(i + 1), f"Change point {i + 1}\n{point.describe()}"))
    if reached is not None and reached.status == REACHED:
        refs.append((float(reached.reached_age), "M", f"{reached.title}\nreached {_when(life, reached.reached_age)}"))
    refs = _merged(sorted(refs, key=lambda r: r[0]), 24 / (width - 72) * max(life.span, 1))
    frame = c.Frame(height=height, width=width, top=30 if refs else 12)
    frame.x0, frame.x1 = 0.0, float(max(life.span, 1))
    frame.y0, frame.y1 = min(ticks[0], float(pool.min())), max(ticks[-1], float(pool.max()))
    parts = [c._y_axis(frame, ticks), _x_axis(frame, max(life.span, 1))]
    ok = np.isfinite(low) & np.isfinite(high)
    for segment in c._segments(ok):
        top = " L".join(f"{frame.x(ages[i]):.1f},{frame.y(high[i]):.1f}" for i in segment)
        bottom = " L".join(f"{frame.x(ages[i]):.1f},{frame.y(low[i]):.1f}" for i in reversed(segment))
        parts.append(f'<path d="M{top} L{bottom} Z" fill="var(--s1)" fill-opacity="0.16" stroke="none"/>')
    parts.append(c._refs(frame, refs))

    def line(y: np.ndarray, attrs: str) -> None:
        for segment in c._segments(np.isfinite(y)):
            if len(segment) == 1:
                i = segment[0]
                parts.append(f'<circle cx="{frame.x(ages[i]):.1f}" cy="{frame.y(y[i]):.1f}" r="2" {attrs}/>')
                continue
            d = " L".join(f"{frame.x(ages[i]):.1f},{frame.y(y[i]):.1f}" for i in segment)
            parts.append(f'<path class="series" d="M{d}" {attrs}/>')

    if has_chance:
        line(chance, 'stroke="var(--ink2)" style="stroke-width:1.5;stroke-dasharray:2 4"')
    line(value, 'stroke="var(--s1)" style="stroke-width:1;opacity:.5"')
    line(trend, 'stroke="var(--s1)"')
    series = [("daily value", value, "var(--s1)"), ("trend", trend, "var(--s1)")]
    if has_chance:
        series.append(("chance", chance, "var(--ink2)"))
    parts.append(f'<line class="cross" x1="0" x2="0" y1="{frame.plot_top:.1f}" y2="{frame.plot_bottom:.1f}" '
                 f'style="display:none"/>')
    parts.extend(f'<circle class="hover-dot" r="4" fill="{color}" stroke="var(--surface)" stroke-width="2" '
                 f'style="display:none"/>' for _, _, color in series)
    labels = [f"day {int(a)} · {d}" for a, d in zip(ages, frame_data["day"])]
    payload = {"x": [round(frame.x(a), 2) for a in ages], "label": labels, "left": frame.plot_left,
               "right": frame.plot_right, "width": width,
               "series": [{"name": name, "color": color,
                           "y": [None if not math.isfinite(v) else round(float(v), 6) for v in ys],
                           "py": [None if not math.isfinite(v) else round(frame.y(v), 2) for v in ys]}
                          for name, ys, color in series]}
    keys = ('<span><span class="thin"></span>daily value</span>'
            f'<span><span class="key" style="background:var(--s1)"></span>trend ({smooth_days}-day mean)</span>'
            '<span><span class="swatch"></span>95% band of the trend</span>'
            + ('<span><span class="dots"></span>chance' + (f" ({c.esc(item.chance_label)})" if item.chance_label
                                                           else "") + '</span>' if has_chance else "")
            + ('<span><span class="dash"></span>change points (numbered)'
               + ('; M: the milestone reached' if any(r[1] == "M" for r in refs) else "") + '</span>' if refs else ""))
    sub = f"{len(frame_data)} measured days" + (f"; {item.note}" if item.note else "")
    rows = [[f"{int(a)}", d, r.n, r.value, r.trend, r.band_lo, r.band_hi, r.chance if has_chance else None,
             r.version] for a, d, r in zip(ages, frame_data["day"], frame_data.itertuples())]
    notes = _trajectory_notes(item)
    return (f'<div class="traj"><figure class="chart line"><figcaption><div class="title">{title}</div>'
            f'<p class="sub">{c.esc(sub)}</p></figcaption><div class="legend">{keys}</div>'
            f'<svg class="plot" viewBox="0 0 {width} {height}" role="img" aria-label="{title}: daily value, '
            f'trend{", chance" if has_chance else ""}" tabindex="0">{"".join(parts)}</svg>'
            f'<script type="application/json" class="chart-data">{c.script_json(payload)}</script>'
            + c.table_view(["age", "date", "n", "value", "trend", "band low", "band high", "chance", "version"], rows,
                           numeric=[2, 3, 4, 5, 6, 7])
            + f"</figure>{notes}</div>")


def _merged(refs: List[Tuple[float, str, str]], close: float) -> List[Tuple[float, str, str]]:
    """Reference lines closer than ``close`` (in days) drawn as one, their labels joined:
    numbers stacked on one another cannot be read."""
    out: List[Tuple[float, str, str]] = []
    for at, short, full in refs:
        if out and at - out[-1][0] < close:
            first, label, text = out[-1]
            out[-1] = (first, f"{label}·{short}", f"{text}\n{full}")
        else:
            out.append((at, short, full))
    return out


def _trajectory_notes(item: Trajectory) -> str:
    """The notes under a trajectory's chart: its change points (or why there are none), its
    plateaus, its rising and falling stretches, and where the instrument's version changed."""
    lines = []
    if item.change_points:
        lines.append("Change points: " + "; ".join(f"({i + 1}) {p.describe()}" for i, p in enumerate(item.change_points))
                     + ".")
    elif item.note:
        lines.append(item.note + ".")
    else:
        lines.append("No change point (permutation test).")
    plateaus = item.plateaus
    if plateaus:
        lines.append("Plateaus: " + "; ".join(f"day {s.from_age}–{s.to_age} at {s.mean:.3g}" for s in plateaus) + ".")
    moving = [s for s in item.segments if s.kind in ("rising", "falling")]
    if moving:
        lines.append("Trends: " + "; ".join(f"day {s.from_age}–{s.to_age} {s.kind} ({s.slope:+.3g} a day, "
                                            f"p {_p(s.p_trend)})" for s in moving) + ".")
    if item.version_changes:
        lines.append("A new version of the instrument from day " + ", ".join(f"{a} ({v})" for a, v in item.version_changes)
                     + ": compare within one version.")
    return '<ul class="cp">' + "".join(f"<li>{c.esc(line)}</li>" for line in lines) + "</ul>"


# ------------------------------------------------------------------ the summary
def _item(r: Result, life: Life) -> str:
    """One milestone in the summary: for one reached, when it was reached and confirmed, its
    first glimpse, its statistic against chance and combined p, when it was lost, and a
    quote; for any other, the reason."""
    if r.status == REACHED:
        text = (f"<b>{c.esc(r.title)}</b> — day {r.reached_age} ({c.esc(r.reached)}), confirmed day "
                f"{r.confirmed_age}")
        if r.first_seen_age is not None and r.first_seen_age < r.reached_age:
            text += f"; first glimpsed day {r.first_seen_age}"
        if r.statistic is not None and r.chance is not None:
            text += f"; {_fmt(r.statistic)} against chance {_fmt(r.chance)}"
        if r.p is not None:
            text += f", combined p {_p(r.p)}"
        if r.lost:
            text += ("; lost " + ", ".join(f"day {a}–{'now' if b is None else b}" for a, b in r.lost)
                     + (", holding again now" if r.now == "holding" else ", not regained"))
        if r.quotes:
            text += f' <span class="quote">“{c.esc(r.quotes[0][:80])}”</span>'
        return f"<li>{text}</li>"
    return f"<li><b>{c.esc(r.title)}</b> — {c.esc(r.reason)}</li>"


def summary(assessment: Assessment) -> str:
    """The summary card: the milestones grouped by status (reached, glimpsed, not yet, not
    computable), and the caveats to read them with."""
    life = assessment.life
    groups = assessment.by_status()
    heads = ((REACHED, "Reached robustly", "good", "✓"), (GLIMPSED, "Glimpsed, not robust", "info", "~"),
             (NOT_YET, "Not yet", "info", "·"), (NOT_COMPUTABLE, "Can't be computed from this record", "info", "–"))
    columns = []
    for status, label, kind, icon in heads:
        items = groups[status]
        body = "".join(_item(r, life) for r in items) if items else '<li class="muted">None.</li>'
        columns.append(f'<div class="{"reached" if status == REACHED else ""}"><h3><span class="badge"><span '
                       f'class="icon {kind}" aria-hidden="true">{icon}</span>{c.esc(label)}</span><span '
                       f'class="count">{len(items)}</span></h3><ul>{body}</ul></div>')
    caveats = [
        "A milestone is a criterion over the record, not proof of the capacity: each says what it can and cannot show "
        "(table below). The battery runs on a fork of the checkpoint, not on the life itself.",
        "Robust means an event recurred on several days of a short window, or a test passed with its controls on "
        "several measured days in a row. A single lucky day is a glimpse and never counts.",
        "Speech milestones read only its own voice: words a borrowed voice worded, thoughts, echoes of what it had just "
        "heard and forgotten words are not evidence.",
        "Ages count days since its first day; days without a measurement are skipped, not filled in.",
    ]
    return ('<section class="card"><h2>Summary</h2><p class="sub">What it has reached, kept apart from what it has '
            'only glimpsed and what is not there yet.</p>'
            f'<div class="statuses">{columns[0]}<div class="summary">{"".join(columns[1:])}</div></div>'
            '<h3 class="sub" style="margin-top:14px">Read these with care</h3><ul class="notes sub">'
            + "".join(f"<li>{c.esc(t)}</li>" for t in caveats) + "</ul></section>")


def details(results: Sequence[Result], life: Life) -> str:
    """The card on each milestone: a table of its status, ages, statistic and chance, p,
    stability, what happened since and the evidence rows, with how each is judged folded
    below."""
    rows = []
    for r in results:
        after = ""
        if r.status == REACHED:
            after = ("lost " + ", ".join(f"{a}–{'now' if b is None else b}" for a, b in r.lost) + "; " if r.lost else "") \
                + ("holding" if r.now == "holding" else "lost now")
        rows.append([r.short, r.status, r.first_seen_age, r.reached_age, r.confirmed_age, _fmt(r.statistic),
                     _fmt(r.chance), _p(r.p), "" if r.stability is None else f"{r.stability:.0%}", after,
                     " ".join(str(s) for s in r.evidence[:4]) + (" …" if len(r.evidence) > 4 else "")])
    criteria = [[r.short, r.title, r.criterion, r.why, r.statistic_label, r.p_label] for r in results]
    return ('<section class="card"><h2>Each milestone</h2><p class="sub">Days are its age. Statistic and chance: the '
            'mean over the measured days that reached it (events: qualifying days in the window). Stability: the share '
            'of the days since it was reached on which it held. Evidence: the rows (seq) of the robust run.</p>'
            + c.table(["milestone", "status", "first seen", "reached", "confirmed", "statistic", "chance", "p",
                       "stability", "since (days)", "evidence (seq)"], rows, numeric=[2, 3, 4, 5, 6, 7, 8],
                      scroll=True)
            + '<details class="table-view"><summary>How each is judged</summary>'
            + c.table(["milestone", "in full", "criterion", "what it shows", "statistic", "p"], criteria, scroll=True)
            + "</details></section>")


def periods(assessment: Assessment) -> str:
    """The card comparing each trajectory's daily values in one development period with the
    next."""
    table = assessment.comparisons
    rows = [[r.trajectory, r.period_a, r.period_b, r.n_a, r.n_b, r.mean_a, r.mean_b, r.difference, r.hedges_g,
             r.cliffs_delta, _p(r.p)] for r in table.itertuples()] if not table.empty else []
    return ('<section class="card"><h2>Development periods compared</h2><p class="sub">Each trajectory’s daily values '
            'in one period against the next (analysis.compare: difference of means, Hedges’ g, Cliff’s delta, a '
            'two-sided permutation p). Daily values of one life are not independent, so read p as a guide.</p>'
            + c.table(["trajectory", "period (days)", "next period", "n", "next n", "mean", "next mean",
                       "difference", "Hedges’ g", "Cliff’s δ", "p"], rows, numeric=[3, 4, 5, 6, 7, 8, 9], scroll=True,
                      empty="Not enough days in two periods yet.") + "</section>")


# ------------------------------------------------------------------ the page
def milestones_report(data: ResearchData, identified: bool = False, definitions: Optional[Definitions] = None,
                      seed: int = 0) -> str:
    """The HTML development report: milestones, trajectories, periods, summary."""
    if not identified:
        data = pseudonymise(data)
    definitions = definitions or load_definitions()
    assessment = assess(data, definitions, seed=seed)
    life = assessment.life
    if life is None:
        body = [_header("Development report", "Milestones and trajectories", "No rows in the record yet.", data),
                '<section class="card"><p class="empty">Nothing to show: the record holds no rows.</p></section>',
                _record_card(data), _footer(data)]
        return c.page("Milestones and trajectories", "".join(body))
    groups = assessment.by_status()
    meta = (f"Its first day {life.first_day.isoformat()} · {life.span} days of age · {len(life.active)} days with "
            f"rows · definitions v{definitions.version}")
    body = [f"<style>{EXTRA_STYLE}</style>",
            _header("Development report", "Milestones and trajectories", meta, data),
            c.tiles([("Age", f"{life.span} days", f"since {life.first_day.isoformat()}"),
                     ("Reached robustly", f"{len(groups[REACHED])}", f"of {len(assessment.milestones)} milestones"),
                     ("Glimpsed", f"{len(groups[GLIMPSED])}", "seen, never robust"),
                     ("Not yet", f"{len(groups[NOT_YET])}", ""),
                     ("Can't be computed", f"{len(groups[NOT_COMPUTABLE])}", "the record lacks what they need")]),
            summary(assessment),
            f'<section class="card"><h2>Timeline</h2>{timeline(assessment.milestones, life)}</section>',
            details(assessment.milestones, life)]
    by_id = {r.id: r for r in assessment.milestones}
    charts = [trajectory_chart(t, life, by_id.get(t.milestone), int(definitions.settings["smooth_days"]))
              for t in assessment.trajectories]
    # Built apart, not inside the f-string below: a quote of the f-string's own kind inside
    # its braces parses only on Python 3.12 and later, and ./hbp runs on 3.9 and newer.
    drawn = "".join(charts) if charts else '<p class="empty">No trajectories defined.</p>'
    body.append('<section class="card"><h2>Trajectories</h2><p class="sub">One number per measured day on its age. The '
                'trend is the mean of the daily values in a centred window; the band its 95% t-interval. Change points '
                'are found by binary segmentation, each kept only if a permutation test of the best split gives '
                f'p &lt; {definitions.settings["alpha"]:g} (deeper splits at a stricter level); a level stretch of '
                f'{definitions.settings["plateau_days"]} days or more is a plateau.</p>'
                f'<div class="grid2">{drawn}'
                '</div></section>')
    body.append(periods(assessment))
    body.append(_record_card(data))
    body.append(_footer(data).replace("brain.research.report", "brain.research.milestones_report"))
    return c.page("Milestones and trajectories", "".join(body))
