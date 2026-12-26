"""Inline SVG charts, tables and the page chrome for the research reports.

Everything a report needs is in the file: no fonts, scripts or styles are fetched, so a
report opens offline, years later, exactly as it was written. The charts follow one
system: one y-axis per chart, 2px lines, thin bars with a 4px rounded end, hairline
grid, markers as dashed reference lines numbered like the timeline, a legend whenever
there are two or more series, every text in the text inks (never a series colour),
and a table view under every chart. Colours are the validated categorical order (slots
1-4 for lines and bars; at most 3 hues where marks can sit next to any other mark, as
on the timeline), each with its own step for the dark theme. Light and dark follow the
reader's system, and a button overrides it.

All text from the record is escaped (``esc``); tooltips are filled with
``textContent``. JSON put inside a ``<script>`` has ``<`` escaped.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

W = 960                                   # every chart's viewBox width
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
MAX_POINTS = 600                          # a line is binned to at most this many points


def esc(value: Any) -> str:
    """``value`` as text safe in HTML (``None`` as nothing), quotes escaped too."""
    return html.escape("" if value is None else str(value), quote=True)


def script_json(value: Any) -> str:
    """``value`` as JSON safe inside a ``<script>`` element: every ``<`` escaped."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str).replace("<", "\\u003c")


def finite(value: Any) -> Optional[float]:
    """``value`` as a finite float, or ``None`` when it is not a number or not finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fmt(value: Any, digits: int = 3) -> str:
    """A number for a table or an axis: whole numbers with thousands separators, others to
    ``digits`` significant figures (large ones rounded); a missing value as ``–``, and
    anything that is not a number as its text."""
    number = finite(value)
    if number is None:
        return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)
    if number == int(number) and abs(number) < 1e15:
        return f"{int(number):,}"
    return f"{number:.{digits}g}" if abs(number) < 1e5 else f"{number:,.0f}"


def clock(t: Optional[float], seconds: bool = True) -> str:
    """The UTC time of day of ``t`` (seconds since the epoch), with or without seconds;
    ``""`` for ``None``."""
    if t is None:
        return ""
    stamp = dt.datetime.fromtimestamp(float(t), dt.timezone.utc)
    return stamp.strftime("%H:%M:%S" if seconds else "%H:%M")


def when(t: Optional[float]) -> str:
    """The UTC date and time of ``t`` (seconds since the epoch); ``""`` for ``None``."""
    if t is None:
        return ""
    return dt.datetime.fromtimestamp(float(t), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def duration(seconds: Optional[float]) -> str:
    """A length of time in words: seconds, minutes and seconds, or hours and minutes."""
    if seconds is None or not math.isfinite(seconds):
        return "–"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


# ------------------------------------------------------------------ the page
STYLE = """
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --ring: rgba(11,11,11,0.10); --wash: rgba(11,11,11,0.04);
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600;
  --good: #0aac23; --good-text: #006c10; --warning: #fbb315; --serious: #f18a59; --critical: #dc3c3d;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink2: #9c9c9c;
    --grid: #303030; --axis: #474747; --ring: rgba(255,255,255,0.10); --wash: rgba(255,255,255,0.05);
    --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --good-text: #53c556;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink2: #9c9c9c;
  --grid: #303030; --axis: #474747; --ring: rgba(255,255,255,0.10); --wash: rgba(255,255,255,0.05);
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --good-text: #53c556;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 14px/1.45 FONT; }
main { max-width: 1040px; margin: 0 auto; padding: 24px 20px 48px; }
header.top { display: flex; gap: 16px; align-items: flex-start; justify-content: space-between; margin-bottom: 16px; }
header.top h1 { font-size: 24px; line-height: 1.25; margin: 2px 0 6px; font-weight: 600; }
.eyebrow { color: var(--ink2); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }
.meta { color: var(--ink2); margin: 0 0 8px; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; }
.badge { display: inline-flex; gap: 6px; align-items: center; border: 1px solid var(--ring); background: var(--surface);
  border-radius: 999px; padding: 2px 10px; font-size: 12px; color: var(--ink); }
.badge .icon { display: inline-grid; place-items: center; width: 16px; height: 16px; border-radius: 50%;
  color: #ffffff; font-size: 11px; font-weight: 700; }
.icon.good { background: var(--good); } .icon.critical { background: var(--critical); }
.icon.warning { background: var(--warning); color: #0b0b0b; } .icon.info { background: var(--ink2); }
button { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--ring);
  border-radius: 8px; padding: 4px 12px; cursor: pointer; }
button:hover { border-color: var(--axis); }
section.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; padding: 16px 18px;
  margin: 14px 0; }
section.card > h2 { font-size: 16px; margin: 0 0 4px; font-weight: 600; }
.sub { color: var(--ink2); font-size: 13px; margin: 0 0 12px; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 0 24px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin: 14px 0; }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; padding: 10px 14px; }
.tile .label { color: var(--ink2); font-size: 12px; }
.tile .value { font-size: 22px; font-weight: 600; line-height: 1.3; }
.tile .note { color: var(--ink2); font-size: 12px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th { text-align: left; color: var(--ink2); font-weight: 500; border-bottom: 1px solid var(--axis); padding: 4px 8px; }
td { border-top: 1px solid var(--grid); padding: 4px 8px; vertical-align: top; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.time { white-space: nowrap; font-variant-numeric: tabular-nums; color: var(--ink2); }
tr.marker td { background: var(--wash); }
.scroll { max-height: 520px; overflow: auto; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; overflow-wrap: anywhere; }
.muted { color: var(--ink2); }
.empty { color: var(--ink2); font-style: italic; }
figure.chart { margin: 8px 0 16px; }
figure.chart figcaption .title { font-weight: 600; }
figure.chart figcaption .sub { margin: 0 0 4px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 12px; color: var(--ink2); margin: 2px 0 4px; }
.legend .key { display: inline-block; width: 16px; height: 2px; border-radius: 1px; vertical-align: middle; margin-right: 6px; }
.legend .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; vertical-align: middle; margin-right: 6px; }
.legend .dash { display: inline-block; width: 16px; border-top: 1.5px dashed var(--ink2); vertical-align: middle; margin-right: 6px; }
svg.plot { width: 100%; height: auto; display: block; overflow: visible; }
svg.plot text { fill: var(--ink2); font: 11px FONT; }
svg.plot text.ink { fill: var(--ink); }
svg.plot .gridline { stroke: var(--grid); stroke-width: 1; }
svg.plot .axisline { stroke: var(--axis); stroke-width: 1; }
svg.plot .ref { stroke: var(--ink2); stroke-width: 1.5; stroke-dasharray: 6 4; }
svg.plot .series { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
svg.plot .cross { stroke: var(--axis); stroke-width: 1; }
svg.plot .mark { cursor: default; outline: none; }
svg.plot .mark:hover .shape, svg.plot .mark:focus .shape { opacity: .75; }
svg.plot .mark:focus-visible .hit { stroke: var(--ink); stroke-width: 1; }
svg.plot:focus-visible { outline: 2px solid var(--axis); outline-offset: 2px; }
details.table-view { margin: 4px 0 0; }
details.table-view summary { color: var(--ink2); font-size: 12px; cursor: pointer; }
.tip { position: fixed; z-index: 10; pointer-events: none; background: var(--surface); color: var(--ink);
  border: 1px solid var(--ring); border-radius: 8px; padding: 6px 10px; font-size: 12px; max-width: 360px;
  box-shadow: 0 4px 16px rgba(0,0,0,.12); }
.tip .row { display: flex; gap: 6px; align-items: baseline; }
.tip .k { display: inline-block; width: 12px; height: 2px; flex: none; align-self: center; }
.tip b { font-weight: 600; }
.tip .rest { color: var(--ink2); }
footer { color: var(--ink2); font-size: 12px; margin-top: 24px; }
@media print { button { display: none; } section.card { break-inside: avoid; } }
""".replace("FONT", FONT)

SCRIPT = r"""
(() => {
  const root = document.documentElement;
  const toggle = document.getElementById('theme');
  if (toggle) {
    const dark = () => root.dataset.theme ? root.dataset.theme === 'dark'
      : window.matchMedia('(prefers-color-scheme: dark)').matches;
    const label = () => { toggle.textContent = dark() ? 'Light' : 'Dark'; };
    toggle.addEventListener('click', () => { root.dataset.theme = dark() ? 'light' : 'dark'; label(); });
    label();
  }
  const tip = document.createElement('div');
  tip.className = 'tip'; tip.hidden = true; tip.setAttribute('role', 'status');
  document.body.appendChild(tip);
  const place = (x, y) => {
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
    tip.style.left = Math.max(8, left) + 'px'; tip.style.top = Math.max(8, top) + 'px';
  };
  const fill = rows => {
    tip.replaceChildren();
    for (const [strong, rest, color] of rows) {
      const row = document.createElement('div'); row.className = 'row';
      if (color) { const k = document.createElement('span'); k.className = 'k'; k.style.background = color; row.append(k); }
      const b = document.createElement('b'); b.textContent = strong; row.append(b);
      if (rest) { const s = document.createElement('span'); s.className = 'rest'; s.textContent = rest; row.append(s); }
      tip.append(row);
    }
    tip.hidden = false;
  };
  const hide = () => { tip.hidden = true; };
  for (const el of document.querySelectorAll('[data-tip]')) {
    const rows = () => el.dataset.tip.split('\n').map((line, i) => i === 0 ? [line, '', ''] : ['', line, '']);
    el.addEventListener('pointerenter', e => { fill(rows()); place(e.clientX, e.clientY); });
    el.addEventListener('pointermove', e => place(e.clientX, e.clientY));
    el.addEventListener('pointerleave', hide);
    el.addEventListener('focus', () => { const r = el.getBoundingClientRect(); fill(rows()); place(r.right, r.top); });
    el.addEventListener('blur', hide);
  }
  for (const fig of document.querySelectorAll('figure.line')) {
    const data = JSON.parse(fig.querySelector('script.chart-data').textContent);
    const svg = fig.querySelector('svg'); const cross = svg.querySelector('.cross');
    const dots = [...svg.querySelectorAll('.hover-dot')];
    let index = -1;
    const show = (i, x, y) => {
      if (i < 0 || i >= data.x.length) return;
      index = i;
      const px = data.x[i];
      cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.style.display = '';
      const rows = [[data.label[i], '', '']];
      data.series.forEach((s, k) => {
        const v = s.y[i];
        const dot = dots[k];
        if (v === null) { dot.style.display = 'none'; rows.push(['–', ' ' + s.name, s.color]); return; }
        dot.setAttribute('cx', px); dot.setAttribute('cy', s.py[i]); dot.style.display = '';
        rows.push([Number(v).toPrecision(3), ' ' + s.name, s.color]);
      });
      fill(rows); place(x, y);
    };
    const nearest = px => {
      let lo = 0, hi = data.x.length - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (data.x[mid] < px) lo = mid; else hi = mid; }
      return Math.abs(data.x[lo] - px) <= Math.abs(data.x[hi] - px) ? lo : hi;
    };
    svg.addEventListener('pointermove', e => {
      const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      const p = pt.matrixTransform(svg.getScreenCTM().inverse());
      if (p.x < data.left || p.x > data.right) { leave(); return; }
      show(nearest(p.x), e.clientX, e.clientY);
    });
    const leave = () => { cross.style.display = 'none'; dots.forEach(d => d.style.display = 'none'); hide(); };
    svg.addEventListener('pointerleave', leave);
    svg.addEventListener('blur', leave);
    svg.addEventListener('keydown', e => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      e.preventDefault();
      const next = Math.max(0, Math.min(data.x.length - 1, (index < 0 ? 0 : index + (e.key === 'ArrowRight' ? 1 : -1))));
      const r = svg.getBoundingClientRect();
      show(next, r.left + (data.x[next] / data.width) * r.width, r.top + 20);
    });
  }
})();
"""


def page(title: str, body: str) -> str:
    """A whole report page: ``body`` in the page chrome, with every style and script inline."""
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<meta name=\"color-scheme\" content=\"light dark\">"
            f"<title>{esc(title)}</title><style>{STYLE}</style></head>"
            f"<body><main>{body}</main><script>{SCRIPT}</script></body></html>\n")


def badge(text: str, status: str = "info", icon: str = "i") -> str:
    """A small status badge: an icon (coloured by ``status``) and ``text``."""
    return (f'<span class="badge"><span class="icon {esc(status)}" aria-hidden="true">{esc(icon)}</span>'
            f'{esc(text)}</span>')


def tiles(items: Sequence[Tuple[str, str, str]]) -> str:
    """A row of summary tiles, each ``(label, value, note)``."""
    out = "".join(f'<div class="tile"><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div>'
                  f'<div class="note">{esc(note)}</div></div>' for label, value, note in items)
    return f'<div class="tiles">{out}</div>'


def table(columns: Sequence[str], rows: Iterable[Sequence[Any]], numeric: Sequence[int] = (),
          time_columns: Sequence[int] = (), row_classes: Optional[Sequence[str]] = None, scroll: bool = False,
          empty: str = "Nothing recorded.") -> str:
    """An HTML table of ``rows`` under ``columns``: ``numeric`` columns right-aligned and
    formatted (``fmt``), ``time_columns`` styled as times, an optional class per row, and an
    ``empty`` sentence when there are no rows; with ``scroll``, in a scrolling box."""
    rows = list(rows)
    if not rows:
        return f'<p class="empty">{esc(empty)}</p>'
    head = "".join(f'<th class="{"num" if i in numeric else ""}" scope="col">{esc(c)}</th>'
                   for i, c in enumerate(columns))
    body = []
    for r, row in enumerate(rows):
        cls = f' class="{esc(row_classes[r])}"' if row_classes and row_classes[r] else ""
        cells = []
        for i, value in enumerate(row):
            kind = "num" if i in numeric else "time" if i in time_columns else ""
            text = fmt(value) if i in numeric else ("" if value is None or value != value else value)
            cells.append(f'<td class="{kind}">{esc(text)}</td>')
        body.append(f"<tr{cls}>{''.join(cells)}</tr>")
    out = f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'
    return f'<div class="scroll">{out}</div>' if scroll else out


def table_view(columns: Sequence[str], rows: Iterable[Sequence[Any]], numeric: Sequence[int] = ()) -> str:
    """A chart's data as a table, folded under a ``Table view`` summary."""
    return (f'<details class="table-view"><summary>Table view</summary>'
            f'{table(columns, rows, numeric=numeric, scroll=True)}</details>')


def legend(entries: Sequence[Tuple[str, str]], kind: str = "key", refs: str = "") -> str:
    """Series keys (only for two or more series) and, with ``refs``, what the dashed
    lines are."""
    items = "".join(f'<span><span class="{kind}" style="background:{color}"></span>{esc(name)}</span>'
                    for name, color in entries) if len(entries) >= 2 else ""
    if refs:
        items += f'<span><span class="dash"></span>{esc(refs)}</span>'
    return f'<div class="legend">{items}</div>' if items else ""


def slot(i: int) -> str:
    """The CSS colour of categorical slot ``i`` (four slots, repeating)."""
    return f"var(--s{i % 4 + 1})"


# ------------------------------------------------------------------ scales
def nice_ticks(lo: float, hi: float, count: int = 5) -> List[float]:
    """About ``count`` round tick values covering ``lo`` to ``hi`` (steps of 1, 2, 2.5 or 5
    times a power of ten); a span of nothing is widened by half a unit each way."""
    if not math.isfinite(lo) or not math.isfinite(hi):
        return [0.0, 1.0]
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    raw = (hi - lo) / max(1, count)
    power = 10 ** math.floor(math.log10(raw))
    step = min((m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw), default=10 * power)
    first = math.floor(lo / step) * step
    ticks, value = [], first
    while value < hi + step * 0.999:
        ticks.append(round(value, 10))
        value += step
    return ticks


_DAY = 86400
#: Steps between time ticks, in seconds: up to a year, so a chart of a whole life (the
#: development report, years of days) keeps to ``count`` labels instead of one a week.
_TIME_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, _DAY,
               2 * _DAY, 7 * _DAY, 14 * _DAY, 30 * _DAY, 61 * _DAY, 91 * _DAY, 182 * _DAY, 365 * _DAY)


def time_ticks(lo: float, hi: float, count: int = 7, days: bool = False) -> List[Tuple[float, str]]:
    """``(time, label)`` ticks from ``lo`` to ``hi`` (seconds since the epoch) at the
    smallest step in ``_TIME_STEPS`` that gives at most ``count`` of them (whole days only
    with ``days``), labelled as clock times, or as dates for steps of a day or more."""
    span = max(hi - lo, 1e-9)
    steps = [s for s in _TIME_STEPS if s >= _DAY] if days else _TIME_STEPS
    step = next((s for s in steps if span / s <= count), steps[-1])
    first = math.ceil(lo / step) * step
    out = []
    value = first
    while value <= hi + 1e-9:
        if step >= _DAY:
            # Month and day; with the year once the chart spans most of one.
            label = dt.datetime.fromtimestamp(value, dt.timezone.utc).strftime(
                "%Y-%m-%d" if span > 300 * _DAY else "%m-%d")
        else:
            label = clock(value, seconds=step < 60)
        out.append((value, label))
        value += step
    return out


@dataclass
class Frame:
    """A plot's geometry: the drawing area inside the viewBox."""

    height: int
    width: int = W
    left: int = 56
    right: int = 16
    top: int = 22
    bottom: int = 26
    x0: float = 0.0
    x1: float = 1.0
    y0: float = 0.0
    y1: float = 1.0

    @property
    def plot_left(self) -> float:
        """The drawing area's left edge, in viewBox units."""
        return float(self.left)

    @property
    def plot_right(self) -> float:
        """The drawing area's right edge, in viewBox units."""
        return float(self.width - self.right)

    @property
    def plot_top(self) -> float:
        """The drawing area's top edge, in viewBox units."""
        return float(self.top)

    @property
    def plot_bottom(self) -> float:
        """The drawing area's bottom edge, in viewBox units."""
        return float(self.height - self.bottom)

    def x(self, value: float) -> float:
        """Where ``value`` falls across the drawing area (``x0`` at the left edge, ``x1`` at
        the right)."""
        span = self.x1 - self.x0 or 1.0
        return self.plot_left + (value - self.x0) / span * (self.plot_right - self.plot_left)

    def y(self, value: float) -> float:
        """Where ``value`` falls up the drawing area (``y0`` at the bottom, ``y1`` at the
        top)."""
        span = self.y1 - self.y0 or 1.0
        return self.plot_bottom - (value - self.y0) / span * (self.plot_bottom - self.plot_top)


def _x_axis(frame: Frame, kind: str) -> str:
    """The x axis: its line and tick labels, as seconds from an anchor (``offset``), dates
    (``day``) or clock times; labels at the edges are anchored inward so they are not cut."""
    parts = [f'<line class="axisline" x1="{frame.plot_left:.1f}" x2="{frame.plot_right:.1f}" '
             f'y1="{frame.plot_bottom:.1f}" y2="{frame.plot_bottom:.1f}"/>']
    count = max(5 if kind == "offset" else 3, round(7 * frame.width / W))
    if kind == "offset":
        ticks = [(v, f"{v:+g} s" if v else "0") for v in nice_ticks(frame.x0, frame.x1, count)
                 if frame.x0 - 1e-9 <= v <= frame.x1 + 1e-9]
    else:
        ticks = time_ticks(frame.x0, frame.x1, count, days=kind == "day")
    for value, label in ticks:
        x = frame.x(value)
        anchor = "start" if x - frame.plot_left < 24 else "end" if frame.plot_right - x < 24 else "middle"
        parts.append(f'<text x="{x:.1f}" y="{frame.plot_bottom + 16:.1f}" text-anchor="{anchor}">{esc(label)}</text>')
    return "".join(parts)


def _y_axis(frame: Frame, ticks: Sequence[float]) -> str:
    parts = []
    for value in ticks:
        y = frame.y(value)
        parts.append(f'<line class="gridline" x1="{frame.plot_left:.1f}" x2="{frame.plot_right:.1f}" '
                     f'y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{frame.plot_left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end">{esc(fmt(value))}</text>')
    return "".join(parts)


def _refs(frame: Frame, refs: Sequence[Tuple[float, str, str]]) -> str:
    """Markers: dashed lines, numbered at the top (the number names it in the legend
    and the tables; the tooltip gives its label)."""
    parts, last_x, row = [], -1e9, 0
    for value, short, full in refs:
        if not (frame.x0 <= value <= frame.x1):
            continue
        x = frame.x(value)
        row = row + 1 if x - last_x < 22 else 0
        last_x = x
        parts.append(f'<g class="mark" tabindex="0" data-tip="{esc(full)}">'
                     f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="{frame.plot_top:.1f}" y2="{frame.plot_bottom:.1f}"/>'
                     f'<rect class="hit" x="{x - 8:.1f}" y="{frame.plot_top - 16:.1f}" width="16" '
                     f'height="{frame.plot_bottom - frame.plot_top + 16:.1f}" fill="transparent"/>'
                     f'<text class="ink" x="{x:.1f}" y="{frame.plot_top - 6 - 11 * (row % 2):.1f}" '
                     f'text-anchor="middle">{esc(short)}</text></g>')
    return "".join(parts)


def _bins(x: np.ndarray, ys: List[np.ndarray], limit: int = MAX_POINTS) -> Tuple[np.ndarray, List[np.ndarray]]:
    """At most ``limit`` points: the mean of equal-width bins of x (a gap stays a gap)."""
    if len(x) <= limit:
        return x, ys
    edges = np.linspace(x.min(), x.max(), limit + 1)
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, limit - 1)
    centres, out = [], [[] for _ in ys]
    for b in range(limit):
        inside = which == b
        if not inside.any():
            continue
        centres.append(float(x[inside].mean()))
        for k, y in enumerate(ys):
            values = y[inside]
            values = values[np.isfinite(values)]
            out[k].append(float(values.mean()) if len(values) else np.nan)
    return np.asarray(centres), [np.asarray(v) for v in out]


def line_chart(title: str, subtitle: str, x: Sequence[float], series: Sequence[Tuple[str, Sequence[float]]],
               refs: Sequence[Tuple[float, str, str]] = (), x_kind: str = "time", height: int = 200,
               y_domain: Optional[Tuple[float, float]] = None,
               bands: Optional[Dict[str, Tuple[Sequence[float], Sequence[float]]]] = None,
               x_range: Optional[Tuple[float, float]] = None, points: bool = False, width: int = W,
               ref_note: str = "markers (numbered as on the timeline)") -> str:
    """One chart, one y-axis: lines over time (``x_kind="time"``, Unix seconds),
    offsets in seconds (``"offset"``) or days (``"day"``). ``bands``: a shaded spread
    per series (e.g. mean ± 1 SD). ``refs``: (x, number, full label) for markers."""
    xs = np.asarray(x, dtype=float)
    ys = [np.asarray([np.nan if v is None else v for v in values], dtype=float) for _, values in series]
    band_arrays = {name: (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
                   for name, (lo, hi) in (bands or {}).items()}
    if len(xs) == 0 or not any(np.isfinite(y).any() for y in ys):
        return (f'<figure class="chart"><figcaption><div class="title">{esc(title)}</div></figcaption>'
                f'<p class="empty">No values recorded.</p></figure>')
    bx, bys = _bins(xs, ys + [a for pair in band_arrays.values() for a in pair])
    ys, extra = bys[:len(ys)], bys[len(ys):]
    band_arrays = {name: (extra[2 * i], extra[2 * i + 1]) for i, name in enumerate(band_arrays)}
    values = np.concatenate([y[np.isfinite(y)] for y in ys] + [a[np.isfinite(a)] for pair in band_arrays.values()
                                                                for a in pair])
    lo, hi = (float(values.min()), float(values.max())) if y_domain is None else y_domain
    ticks = nice_ticks(lo, hi, 4)
    frame = Frame(height=height, width=width, top=30 if refs else 12)
    frame.x0, frame.x1 = x_range if x_range else (float(bx.min()), float(bx.max()))
    if frame.x1 - frame.x0 < 1e-9:
        frame.x0, frame.x1 = frame.x0 - 1, frame.x1 + 1
    frame.y0, frame.y1 = min(ticks[0], lo), max(ticks[-1], hi)
    parts = [_y_axis(frame, ticks), _x_axis(frame, x_kind)]
    for k, (name, _) in enumerate(series):
        if name in band_arrays:
            low, high = band_arrays[name]
            ok = np.isfinite(low) & np.isfinite(high)
            for segment in _segments(ok):
                top = " L".join(f"{frame.x(bx[i]):.1f},{frame.y(high[i]):.1f}" for i in segment)
                bottom = " L".join(f"{frame.x(bx[i]):.1f},{frame.y(low[i]):.1f}" for i in reversed(segment))
                parts.append(f'<path d="M{top} L{bottom} Z" fill="{slot(k)}" fill-opacity="0.12" stroke="none"/>')
    parts.append(_refs(frame, refs))
    for k, y in enumerate(ys):
        ok = np.isfinite(y)
        for segment in _segments(ok):
            d = " L".join(f"{frame.x(bx[i]):.1f},{frame.y(y[i]):.1f}" for i in segment)
            parts.append(f'<path class="series" d="M{d}" stroke="{slot(k)}"/>')
            if points or len(segment) == 1:
                parts.extend(f'<circle cx="{frame.x(bx[i]):.1f}" cy="{frame.y(y[i]):.1f}" r="4" fill="{slot(k)}" '
                             f'stroke="var(--surface)" stroke-width="2"/>' for i in segment)
    parts.append(f'<line class="cross" x1="0" x2="0" y1="{frame.plot_top:.1f}" y2="{frame.plot_bottom:.1f}" '
                 f'style="display:none"/>')
    parts.extend(f'<circle class="hover-dot" r="4" fill="{slot(k)}" stroke="var(--surface)" stroke-width="2" '
                 f'style="display:none"/>' for k in range(len(ys)))
    def label(v: float) -> str:
        """How an x value reads in the tooltip and the table view."""
        if x_kind == "offset":
            return f"{v:+.1f} s"
        if x_kind == "day":
            return dt.datetime.fromtimestamp(v, dt.timezone.utc).strftime("%Y-%m-%d")
        return when(v) + " UTC"

    payload = {"x": [round(frame.x(v), 2) for v in bx], "label": [label(v) for v in bx],
               "left": frame.plot_left, "right": frame.plot_right, "width": width,
               "series": [{"name": name, "color": slot(k),
                           "y": [None if not math.isfinite(v) else round(float(v), 6) for v in ys[k]],
                           "py": [None if not math.isfinite(v) else round(frame.y(v), 2) for v in ys[k]]}
                          for k, (name, _) in enumerate(series)]}
    names = [name for name, _ in series]
    aria = f"{title}: {', '.join(names)}"
    rows = [[label(v)] + [ys[k][i] if math.isfinite(ys[k][i]) else None for k in range(len(ys))]
            for i, v in enumerate(bx)]
    binned = " (binned: the mean of each bin)" if len(xs) > MAX_POINTS else ""
    return (f'<figure class="chart line"><figcaption><div class="title">{esc(title)}</div>'
            f'<p class="sub">{esc(subtitle)}</p></figcaption>'
            f'{legend([(n, slot(k)) for k, n in enumerate(names)], refs=ref_note if refs else "")}'
            f'<svg class="plot" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(aria)}" tabindex="0">'
            f'{"".join(parts)}</svg>'
            f'<script type="application/json" class="chart-data">{script_json(payload)}</script>'
            f'{table_view(["time" + binned] + names, rows, numeric=range(1, len(names) + 1))}</figure>')


def _segments(ok: np.ndarray) -> List[List[int]]:
    out, current = [], []
    for i, good in enumerate(ok):
        if good:
            current.append(i)
        elif current:
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def bar_chart(title: str, subtitle: str, items: Sequence[Tuple[str, float]], unit: str = "",
              value_format=fmt) -> str:
    """Horizontal bars, one series (slot 1), largest first, the value at each tip."""
    items = [(str(label), float(value)) for label, value in items if finite(value) is not None]
    if not items:
        return (f'<figure class="chart"><figcaption><div class="title">{esc(title)}</div></figcaption>'
                f'<p class="empty">Nothing recorded.</p></figure>')
    row, thick = 26, 14
    longest = max(len(label) for label, _ in items)
    left = min(240, 16 + 7 * longest)
    height = 10 + row * len(items) + 4
    top = max(value for _, value in items) or 1.0
    span = W - left - 90
    parts = [f'<line class="axisline" x1="{left}" x2="{left}" y1="4" y2="{height - 4}"/>']
    for i, (label, value) in enumerate(items):
        y = 10 + i * row
        length = max(0.0, value / top * span)
        r = min(4.0, length)
        x0, x1, y0, y1 = left + 1, left + 1 + length, y + (row - thick) / 2, y + (row + thick) / 2
        d = (f"M{x0:.1f},{y0:.1f} L{x1 - r:.1f},{y0:.1f} Q{x1:.1f},{y0:.1f} {x1:.1f},{y0 + r:.1f} "
             f"L{x1:.1f},{y1 - r:.1f} Q{x1:.1f},{y1:.1f} {x1 - r:.1f},{y1:.1f} L{x0:.1f},{y1:.1f} Z")
        text = value_format(value)
        tip = text + (f" {unit}" if unit else "")
        parts.append(f'<g class="mark" tabindex="0" data-tip="{esc(tip)}\n{esc(label)}">'
                     f'<rect class="hit" x="0" y="{y:.1f}" width="{W}" height="{row}" fill="transparent"/>'
                     f'<text x="{left - 8}" y="{y + row / 2 + 4:.1f}" text-anchor="end" class="ink">{esc(label)}</text>'
                     f'<path class="shape" d="{d}" fill="var(--s1)"/>'
                     f'<text class="ink" x="{x1 + 6:.1f}" y="{y + row / 2 + 4:.1f}">{esc(text)}</text></g>')
    return (f'<figure class="chart"><figcaption><div class="title">{esc(title)}</div>'
            f'<p class="sub">{esc(subtitle)}</p></figcaption>'
            f'<svg class="plot" viewBox="0 0 {W} {height}" role="img" aria-label="{esc(title)}">{"".join(parts)}</svg>'
            f'{table_view(["", unit or "value"], items, numeric=[1])}</figure>')


@dataclass
class Lane:
    """One row of a timeline: its name and its marks (each ``{t, color, shape, tip,
    text}``)."""

    name: str
    marks: List[Dict[str, Any]] = field(default_factory=list)    # {t, color, shape, tip, text}


def timeline(title: str, subtitle: str, t0: float, t1: float, lanes: Sequence[Lane],
             refs: Sequence[Tuple[float, str, str]], people: Sequence[Tuple[str, str]]) -> str:
    """Lanes of events over the session, markers as numbered dashed lines across all
    of them. Hover or focus a mark for what it was; the table below lists everything."""
    lane_h = 30
    frame = Frame(height=34 + lane_h * len(lanes) + 26, left=132, top=34)
    frame.x0, frame.x1 = t0, max(t1, t0 + 1)
    parts = [_x_axis(frame, "time")]
    for i, lane in enumerate(lanes):
        y = frame.plot_top + i * lane_h + lane_h / 2
        parts.append(f'<line class="gridline" x1="{frame.plot_left:.1f}" x2="{frame.plot_right:.1f}" '
                     f'y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{frame.plot_left - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" class="ink">'
                     f'{esc(lane.name)}</text>')
        # ringed dots closer than a dot's width paint over each other: a dense lane is drawn as ticks
        dense = len(lane.marks) * 9 > frame.plot_right - frame.plot_left
        for mark in lane.marks:
            x = frame.x(float(mark["t"]))
            color = mark.get("color", "var(--ink2)")
            shape = mark.get("shape", "dot")
            if dense and shape in ("dot", "ring"):
                shape = "tick"
            if shape == "tick":
                drawn = (f'<line class="shape" x1="{x:.1f}" x2="{x:.1f}" y1="{y - 7:.1f}" y2="{y + 7:.1f}" '
                         f'stroke="{color}" stroke-width="1.5"/>')
            elif shape == "ring":
                drawn = (f'<circle class="shape" cx="{x:.1f}" cy="{y:.1f}" r="4" fill="var(--surface)" '
                         f'stroke="{color}" stroke-width="2"/>')
            elif shape == "warn":
                drawn = (f'<path class="shape" d="M{x:.1f},{y - 8:.1f} L{x + 8:.1f},{y + 6:.1f} L{x - 8:.1f},{y + 6:.1f} Z" '
                         f'fill="{color}" stroke="var(--surface)" stroke-width="2"/>'
                         f'<text x="{x:.1f}" y="{y + 4.5:.1f}" text-anchor="middle" style="fill:#0b0b0b;'
                         f'font-weight:700;font-size:10px">!</text>')
            elif shape == "diamond":
                drawn = (f'<path class="shape" d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y:.1f} L{x:.1f},{y + 6:.1f} '
                         f'L{x - 6:.1f},{y:.1f} Z" fill="{color}" stroke="var(--surface)" stroke-width="2"/>')
            else:
                drawn = (f'<circle class="shape" cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" '
                         f'stroke="var(--surface)" stroke-width="2"/>')
            parts.append(f'<g class="mark" tabindex="0" data-tip="{esc(mark.get("tip", ""))}">'
                         f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent"/>{drawn}</g>')
    parts.insert(1, _refs(frame, refs))
    keys = "".join(f'<span><span class="dot" style="background:{c}"></span>{esc(n)}</span>' for n, c in people)
    keys += '<span><span class="dash"></span>markers (numbered; listed below)</span>' if refs else ""
    return (f'<figure class="chart"><figcaption><div class="title">{esc(title)}</div>'
            f'<p class="sub">{esc(subtitle)}</p></figcaption><div class="legend">{keys}</div>'
            f'<svg class="plot" viewBox="0 0 {W} {frame.height}" role="img" aria-label="{esc(title)}">'
            f'{"".join(parts)}</svg></figure>')
