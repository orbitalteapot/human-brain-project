"""Reports: one self-contained HTML page per research session, and one across days.

    python -m brain.research.report SESSION_ID --root research --out session.html
    python -m brain.research.report --development --root research --out development.html
    python -m brain.research.report --milestones --root research --out milestones.html

A **session report** has the session's details, its participants, the chain's verdict
and the provenance of what produced the rows; a timeline with the markers; the
transcript; the state traces (affect, confidence and disturbance, needs,
interoception); the state around each marker; the ethogram and where it spent its
time; whom it acted toward; the measures taken; and the welfare rules that fired.

The **development report** has each measure across days (one chart per result field,
one line per instrument version), daily summaries, response latency by day, and the
sessions, nights and welfare events. Beside it, ``--milestones`` writes the milestones
and trajectories by age (``milestones_report.py``, ``docs/research/milestones.md``).

Both are pseudonymised unless ``--identified`` (names stay on the Spark), and both are
one file with no external resources: they open offline, in light or dark.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from world.api import UNSURE

from . import _charts as c
from .analysis import (ResearchData, attention, daily, development, ethogram, latency, load,
                       marker_locked, measure_values, time_in_place, trace_columns, turns, utc)
from .capture import ENDED_BY
from .export import pseudonymise
from .record import DEFAULT_ROOT, FORGOTTEN, provenance

_GROUP = 4                                    # series per chart (the validated slots)
HALF = 470                                    # a chart in a two-column grid: its text stays full size


# ------------------------------------------------------------------ shared pieces
def _chain(data: ResearchData) -> str:
    verdict = data.verdict
    if verdict.ok:
        return c.badge(f"Chain intact: {verdict.rows:,} rows verified", "good", "✓")
    return c.badge(f"Chain BROKEN after {verdict.rows:,} rows", "critical", "✕")


def _privacy(data: ResearchData) -> str:
    if data.pseudonymised:
        return c.badge("Pseudonymised", "info", "P")
    return c.badge("Identified: names shown (keep on the Spark)", "warning", "!")


def _header(kind: str, title: str, meta: str, data: ResearchData) -> str:
    return (f'<header class="top"><div><div class="eyebrow">{c.esc(kind)}</div><h1>{c.esc(title)}</h1>'
            f'<p class="meta">{c.esc(meta)}</p><div class="badges">{_chain(data)}{_privacy(data)}</div></div>'
            f'<button id="theme" type="button" aria-label="Switch between light and dark">Dark</button></header>')


def _record_card(data: ResearchData, extra: str = "") -> str:
    """The card on the record itself: the chain's verdict (and how many rows are
    unverified), its head, and the provenance rows (code commit, checkpoint and its
    fingerprint) in order."""
    verdict = data.verdict
    status = ("The whole chain was walked before this report was made: every row's hash, every link, "
              "every seq in order." if verdict.ok else
              f"The chain does NOT verify: {verdict.problem}. Rows from the break on are marked unverified "
              f"below and in the exports.")
    unverified = int((~data.events["verified"].fillna(False).astype(bool)).sum()) if not data.events.empty else 0
    head = data.head or {}
    prov = data.provenance
    rows = [[c.when(r.t), r.kind, _s(r.commit)[:12], _yes(r.dirty), _s(r.checkpoint), _s(r.checkpoint_fingerprint)]
            for r in prov.itertuples()] if not prov.empty else []
    return (f'<section class="card"><h2>Record and provenance</h2><p class="sub">{c.esc(status)}</p>'
            + c.table(["", ""], [
                ["Chain", verdict.describe()],
                ["Verified head hash", verdict.head],
                ["head.json", f"seq {head.get('seq', '–')}, hash {head.get('hash', '–')}"],
                ["Rows in this report", f"{len(data.events):,} ({unverified:,} not verified)"],
                ["Record folder", data.root.name]])
            + '<h3 class="sub" style="margin-top:12px">What produced the rows</h3>'
            + c.table(["from (UTC)", "row", "code commit", "uncommitted changes", "checkpoint", "fingerprint"], rows,
                      time_columns=[0], empty="No provenance rows in range.")
            + extra + "</section>")


def _footer(data: ResearchData) -> str:
    code = provenance()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return (f'<footer>Generated {c.esc(now)} by brain.research.report from the record folder '
            f'“{c.esc(data.root.name)}”; analysis code {c.esc((code.get("commit") or "unknown")[:12])}'
            f'{" (uncommitted changes)" if code.get("dirty") else ""}. Every number is read from the record or '
            f'derived as docs/research/analysis.md describes. Times are UTC.</footer>')


def _s(value: Any) -> str:
    """A cell as text: empty for missing values (None or NaN)."""
    return "" if value is None or (isinstance(value, float) and value != value) else str(value)


def _heard_as(row) -> str:
    """How a heard line came: its source (typed, speech, household, world), and for speech
    how sure the ASR host was, marked unsure below ``UNSURE`` as the entity hears it."""
    source = _s(getattr(row, "source", ""))
    confidence = getattr(row, "confidence", None)
    if source != "speech" or not _s(confidence):
        return source
    return f"speech {float(confidence):.2f}" + (", unsure" if float(confidence) < UNSURE else "")


def _yes(value: Any) -> str:
    return "yes" if value is True or value == 1 and value in (True, False) else \
        "no" if value is False or value == 0 and value in (True, False) else ""


def _groups(columns: Sequence[str]) -> List[List[str]]:
    return [list(columns[i:i + _GROUP]) for i in range(0, len(columns), _GROUP)]


def _short(column: str) -> str:
    return column.split(".", 1)[1] if "." in column else column


# ------------------------------------------------------------------ session report
def session_report(data: ResearchData, sid: str, identified: bool = False, replay_href: str = "") -> str:
    """The HTML report for one session (``data``: at least that session's rows;
    ``replay_href``: a link to its replay, ``brain.research.replay``)."""
    if not identified:
        data = pseudonymise(data)
    data = data.subset(session=sid)
    if data.sessions.empty:
        raise KeyError(f"no session {sid} in {data.root}")
    info = data.sessions.iloc[0]
    t0 = float(info["started"]) if c.finite(info["started"]) is not None else data.time_range()[0]
    t1 = float(info["ended"]) if c.finite(info["ended"]) is not None else data.time_range()[1]
    t0 = t0 if t0 is not None else 0.0
    t1 = t1 if t1 is not None else t0 + 1
    utter = data.utterances
    delays = latency(data)
    talk = turns(data)
    markers = data.markers.sort_values("t") if not data.markers.empty else data.markers
    refs = [(float(m.t), str(i + 1), f"Marker {i + 1}: {m.label}\n{c.when(m.t)} UTC" + (f"\n{m.note}" if m.note else ""))
            for i, m in enumerate(markers.itertuples())]
    title = _s(info["title"]) or sid
    status = ("open" if info["open"] else ENDED_BY[str(info.get("ended_by"))]
              if str(info.get("ended_by") or "") in ENDED_BY
              else f"ended ({_s(info['end_reason']) or 'no reason given'})")
    meta = (f"{sid} · protocol {_s(info['protocol']) or '–'} · {c.when(t0)} – {c.when(t1) if not info['open'] else 'now'} UTC"
            f" · {c.duration(info['duration_s'])} · {status} · {'live' if info['live'] else 'not live'}"
            f" · {'learned from at night' if info['learn'] else 'not learned from (learn: false)'}")
    body = [_header("Research session report", title, meta, data)]
    if replay_href:
        body.append(f'<p class="meta"><a href="{c.esc(replay_href)}">Watch the session again: the replay</a></p>')

    heard_people = utter[(utter["kind"] == "heard") & ~utter["media"]] if not utter.empty else utter
    said = utter[(utter["kind"] == "said") & (utter["said_as"] != "thought")] if not utter.empty else utter
    answered = delays[delays["answered"]]
    body.append(c.tiles([
        ("Duration", c.duration(info["duration_s"]), status),
        ("Heard from people", f"{len(heard_people):,}", f"{int(utter['media'].sum()) if not utter.empty else 0} from films"),
        ("Said", f"{len(said):,}", f"{int((utter['said_as'] == 'thought').sum()) if not utter.empty else 0} thoughts"),
        ("Median response", f"{answered['latency_s'].median():.1f} s" if len(answered) else "–",
         f"{len(answered)} of {len(delays)} prompts answered"),
        ("Exchanges", f"{int(talk['exchanges'].sum()) if not talk.empty else 0}", "person turn, then its turn"),
        ("Markers", f"{len(markers)}", f"{len(data.welfare)} welfare events")]))

    body.append(_participants(data, info, talk))
    body.append(_timeline(data, t0, t1, refs, markers))
    body.append(_transcript(data, t0, markers))
    body.append(_traces(data, refs, t0, t1))
    body.append(_locked(data))
    body.append(_behaviour(data))
    body.append(_measures(data))
    body.append(_welfare(data))
    body.append(_record_card(data))
    body.append(_footer(data))
    return c.page(f"{title} — session report", "".join(body))


def _participants(data: ResearchData, info: pd.Series, talk: pd.DataFrame) -> str:
    """The participants card: everyone the session listed and everyone who spoke or was
    spoken to, with their role, whether they withdrew, how much was said each way, and how
    quickly it answered them."""
    names = [n for n in _s(info["participant_names"]).split(";") if n]
    roles = _s(info["participant_roles"]).split(";")
    listed = {name: roles[i] if i < len(roles) else "" for i, name in enumerate(names)}
    stats = {row.person: row for row in talk.itertuples()} if not talk.empty else {}
    people = list(dict.fromkeys(names + sorted(stats)))
    registry = data.registry
    rows = []
    for name in people:
        entry = registry.get(name, {})
        row = stats.get(name)
        rows.append([name, listed.get(name, "") or "(not listed)", entry.get("role") or "", _consent(entry),
                     row.heard if row else 0, row.said_to if row else 0, row.exchanges if row else 0,
                     f"{row.answered}/{row.prompts}" if row else "–",
                     row.median_latency_s if row else None])
    note = ("Names are pseudonyms from the participants registry; U-numbers are people the registry does not list."
            if data.pseudonymised else "Names as the world knows them.")
    if info["participant_names"] == FORGOTTEN:
        note += " This session's participant list was forgotten on request."
    return (f'<section class="card"><h2>Participants</h2><p class="sub">{c.esc(note)} Everyone who spoke or was '
            f'spoken to is listed, whether or not the session named them.</p>'
            + c.table(["person", "in session as", "registry role", "consent", "lines heard", "lines to them", "exchanges",
                       "prompts answered", "median latency (s)"], rows, numeric=[4, 5, 6, 8])
            + "</section>")


def _consent(entry: Dict[str, Any]) -> str:
    """What the participants registry says of someone's consent (``docs/research/consent.md``):
    withdrawn, and when (forgotten since); else the version of the consent text they agreed
    to, said to be out of date when it is not one they take part under (they agree again
    before they take part again), or not for training trips when it predates them (version
    2); else "not needed" for a role that takes part without consent (the owner, the
    household), or "none recorded" for one that needs it. "" for someone the registry does
    not have."""
    from .participants import AGREEABLE, CONSENT_VERSION, NEEDS_CONSENT, trip_consent

    if not entry:
        return ""
    if entry.get("withdrawn"):
        return f"withdrawn {entry['withdrawn']}"
    version = str((entry.get("consent") or {}).get("text_version") or "")
    if version:
        if version not in AGREEABLE:
            return f"version {version} (out of date: version {CONSENT_VERSION} now)"
        return f"version {version}" + ("" if trip_consent(entry) else " (not for training trips)")
    return "none recorded" if entry.get("role") in NEEDS_CONSENT else "not needed"


def _speaker_colors(data: ResearchData) -> Dict[str, str]:
    """The first three people to speak get the three colours that stay distinct next to
    any other; anyone after them shares the neutral ink."""
    utter = data.utterances
    order: List[str] = []
    if not utter.empty:
        for speaker in utter[(utter["kind"] == "heard") & ~utter["media"]]["speaker"]:
            if speaker not in order:
                order.append(speaker)
    return {name: (f"var(--s{i + 1})" if i < 3 else "var(--ink2)") for i, name in enumerate(order)}


def _timeline(data: ResearchData, t0: float, t1: float, refs, markers: pd.DataFrame) -> str:
    """The timeline card: lanes for what it heard from people and from films, what it said
    or thought, its actions (at most 2000 drawn) and the scenarios and welfare rules, with
    the markers as numbered dashed lines and their table below."""
    colors = _speaker_colors(data)
    utter = data.utterances
    heard, films, said, acts, other = (c.Lane("Heard: people"), c.Lane("Heard: films"), c.Lane("Said"),
                                       c.Lane("Actions"), c.Lane("Scenarios, welfare"))
    for row in utter.itertuples() if not utter.empty else []:
        text = _s(row.text)
        if row.kind == "heard" and not row.media:
            how = _heard_as(row)
            heard.marks.append({"t": row.t, "color": colors.get(row.speaker, "var(--ink2)"),
                                "tip": f"{row.speaker}: {text[:160]}{f' ({how})' if how else ''}"
                                       f"\n{c.clock(row.t)} UTC"})
        elif row.kind == "heard":
            films.marks.append({"t": row.t, "shape": "ring", "color": "var(--ink2)",
                                "tip": f"(film) {row.speaker}: {text[:160]}\n{c.clock(row.t)} UTC"})
        else:
            thought = row.said_as == "thought"
            said.marks.append({"t": row.t, "shape": "ring" if thought else "dot", "color": "var(--ink)",
                               "tip": f"{'(thought) ' if thought else ''}{text[:160]}"
                                      f"{(' → ' + row.to) if row.to else ''}\n{c.clock(row.t)} UTC"})
    actions = data.actions
    shown = actions[actions["behaviour"] != "none"] if not actions.empty else actions
    if len(shown) > 2000:
        shown = shown.iloc[np.linspace(0, len(shown) - 1, 2000).astype(int)]
    for row in shown.itertuples() if not shown.empty else []:
        target = getattr(row, "target", None)
        acts.marks.append({"t": row.t, "shape": "tick", "color": "var(--ink2)",
                           "tip": f"{row.behaviour}{(' → ' + str(target)) if isinstance(target, str) and target else ''}"
                                  f"\n{c.clock(row.t)} UTC"})
    for row in data.scenarios.itertuples() if not data.scenarios.empty else []:
        other.marks.append({"t": row.t, "shape": "diamond", "color": "var(--ink)",
                            "tip": f"Scenario: {getattr(row, 'name', '')}\n{c.clock(row.t)} UTC"})
    for row in data.welfare.itertuples() if not data.welfare.empty else []:
        other.marks.append({"t": row.t, "shape": "warn", "color": "var(--warning)",
                            "tip": f"Welfare: {getattr(row, 'rule', '') or getattr(row, 'channel', '')}"
                                   f"\n{getattr(row, 'action', '') or ''}\n{c.clock(row.t)} UTC"})
    lanes = [heard, films, said, acts, other]
    people = [(name, color) for name, color in colors.items() if color != "var(--ink2)"]
    if any(color == "var(--ink2)" for color in colors.values()):
        people.append(("others", "var(--ink2)"))
    marker_rows = [[i + 1, c.clock(m.t), m.label, m.note or "", m.who or ""] for i, m in enumerate(markers.itertuples())]
    return ('<section class="card"><h2>Timeline</h2>'
            + c.timeline("What happened, when", "Heard (coloured by speaker), films (rings), its words (filled: said, "
                         "ring: thought), actions (ticks), scenarios (diamonds) and welfare rules (triangles). A lane "
                         "too crowded for dots is drawn as ticks.",
                         t0, t1, lanes, refs, people)
            + c.table(["#", "time (UTC)", "marker", "note", "by"], marker_rows, time_columns=[1],
                      empty="No markers in this session.")
            + "</section>")


def _transcript(data: ResearchData, t0: float, markers: pd.DataFrame) -> str:
    """The transcript card: every line heard and said, the markers and the scenarios, in
    order."""
    utter = data.utterances
    items: List[Tuple[float, int, List[Any], str]] = []
    for row in utter.itertuples() if not utter.empty else []:
        flags = "film" if row.media else ("thought" if row.said_as == "thought" else
                                          _heard_as(row) if row.kind == "heard" else "")
        items.append((row.t, row.seq, [c.clock(row.t), f"+{c.duration(row.t - t0)}", row.speaker, row.to or "",
                                       row.text, flags], ""))
    for i, m in enumerate(markers.itertuples()):
        items.append((m.t, m.seq, [c.clock(m.t), f"+{c.duration(m.t - t0)}", f"marker {i + 1}", "",
                                   f"{m.label}" + (f" — {m.note}" if m.note else ""), ""], "marker"))
    for row in data.scenarios.itertuples() if not data.scenarios.empty else []:
        items.append((row.t, row.seq, [c.clock(row.t), f"+{c.duration(row.t - t0)}", "scenario", "",
                                       str(getattr(row, "name", "")), ""], "marker"))
    items.sort(key=lambda item: (item[0], item[1]))
    return ('<section class="card"><h2>Transcript</h2><p class="sub">Exactly what was said, in order, with the '
            'markers and scenarios between the lines. “[forgotten]” marks words forgotten on request. The last '
            'column says how a heard line came: typed, speech (recognised from a voice, with how sure the '
            f'recogniser was, 0 to 1; “unsure” below {UNSURE:g}, as the entity hears it), household or world. '
            'Speech can hold words nobody said.</p>'
            + c.table(["time (UTC)", "into session", "from", "to", "words", "how"], [item[2] for item in items],
                      time_columns=[0, 1], row_classes=[item[3] for item in items], scroll=True,
                      empty="Nothing was heard or said.")
            + "</section>")


def _traces(data: ResearchData, refs, t0: float, t1: float) -> str:
    """The card on its inside: affect, confidence and disturbance, then needs and
    interoception (in groups of at most four lines), each over the session with the markers."""
    groups = trace_columns(data)
    states = data.states.sort_values("t") if not data.states.empty else data.states
    if states.empty:
        return ('<section class="card"><h2>Its inside</h2><p class="empty">No state samples were recorded during '
                'this session.</p></section>')
    x = states["t"].to_numpy(float)
    step = float(np.median(np.diff(x))) if len(x) > 1 else 0.0
    sub = f"{len(states):,} state samples, about every {step:.3g} s; dashed lines are the markers."
    charts = []
    titled = [("Affect", groups["affect"], "valence and arousal, as the life reports them"),
              ("Confidence and disturbance", groups["confidence"], "measured confidence and disturbance")]
    for name, columns, what in titled:
        if columns:
            charts.append(c.line_chart(name, f"{what.capitalize()}. {sub}", x,
                                       [(col, states[col].to_numpy(float)) for col in columns], refs=refs,
                                       x_range=(t0, t1)))
    for label, key in (("Needs", "needs"), ("Interoception", "interoception")):
        sets = _groups(groups[key])
        for i, columns in enumerate(sets):
            name = label + (f" ({i + 1} of {len(sets)})" if len(sets) > 1 else "")
            charts.append(c.line_chart(name, sub, x, [(_short(col), states[col].to_numpy(float)) for col in columns],
                                       refs=refs, x_range=(t0, t1)))
    return ('<section class="card"><h2>Its inside, over the session</h2><p class="sub">Each chart has one scale. '
            'Hover for the values at a moment, or use the arrow keys on a focused chart.</p>' + "".join(charts)
            + "</section>")


def _locked(data: ResearchData, before: float = 30.0, after: float = 60.0) -> str:
    """State around the markers: one line per marker label (markers with the same
    label averaged), at most four labels, the most frequent first."""
    markers = data.markers
    groups = trace_columns(data)
    columns = groups["affect"] + groups["confidence"][:1]
    if markers.empty or data.states.empty or not columns:
        return ""
    times = np.sort(data.states["t"].to_numpy(float))
    step = max(float(np.median(np.diff(times))) if len(times) > 1 else 1.0, 0.5)
    labels = markers["label"].fillna("").astype(str).value_counts(sort=True)
    shown = list(labels.index[:_GROUP])
    locked = {label: marker_locked(data, columns, before=before, after=after, step=step,
                                   label="^" + re.escape(label) + "$") for label in shown}
    charts = []
    for column in columns:
        series, bands = [], {}
        offsets = None
        for label in shown:
            part = locked[label].summary
            part = part[part["column"] == column]
            if part.empty or not part["mean"].notna().any():
                continue
            offsets = part["offset"].to_numpy(float)
            n = int(part["n"].max())
            name = f"{label} (n {n})"
            series.append((name, part["mean"].to_numpy(float)))
            if n > 1:
                spread = part["sd"].fillna(0.0)
                bands[name] = ((part["mean"] - spread).to_numpy(float), (part["mean"] + spread).to_numpy(float))
        if not series:
            continue
        shade = len(series) == 1 and bool(bands)
        charts.append(c.line_chart(
            f"{column} around markers", f"{before:g} s before to {after:g} s after each marker; the mean of the "
            f"markers with one label" + (", ± 1 SD shaded" if shade else "") + ".",
            offsets, series, refs=[(0.0, "0", "the marker")], x_kind="offset", height=190, width=HALF,
            ref_note="the marker (offset 0)", bands=bands if shade else None))
    more = (f" {len(labels) - len(shown)} more label{'s' if len(labels) - len(shown) != 1 else ''} not drawn: "
            f"analysis.marker_locked(data, label=…) gives any of them." if len(labels) > len(shown) else "")
    return (f'<section class="card"><h2>Around the markers</h2><p class="sub">The state trace around each marker, '
            f'aligned on the marker, one line per marker label (markers with the same label are averaged; n says how '
            f'many). Samples are interpolated linearly; gaps are left empty.{c.esc(more)}</p>'
            f'<div class="grid2">{"".join(charts)}</div></section>')


def _behaviour(data: ResearchData) -> str:
    """The card on what it did: the ethogram, the time in each place, and whom and what it
    acted toward."""
    gram = ethogram(data)
    places = time_in_place(data)
    toward = attention(data)
    parts = ['<section class="card"><h2>What it did, and where</h2>']
    if not gram.empty:
        total = int(gram["count"].sum())
        parts.append(c.bar_chart("Ethogram", f"Number of actions by behaviour, {total:,} in all (its verb; move or "
                                 "turn when it only moved or turned; none when it did nothing).",
                                 list(zip(gram["behaviour"], gram["count"])), unit="actions"))
    else:
        parts.append('<p class="empty">No actions recorded.</p>')
    if not places.empty:
        parts.append(c.bar_chart("Time in each place", "Minutes, from the place of each state sample; a gap in the "
                                 "samples is not counted anywhere.", list(zip(places["place"], places["seconds"] / 60.0)),
                                 unit="min", value_format=lambda v: f"{v:.1f}"))
    rows = [[r.target, "yes" if r.person else "", r.actions, r.moving_toward, r.verbs, r.state_samples]
            for r in toward.itertuples()]
    parts.append('<h3 class="sub" style="margin-top:8px">Whom and what it acted toward</h3>'
                 + c.table(["target", "a person", "actions", "moving toward", "by verb", "state samples attending"],
                           rows, numeric=[2, 3, 5], empty="No action named a target."))
    parts.append("</section>")
    return "".join(parts)


def _result_text(row: pd.Series) -> str:
    items = []
    for column, value in row.items():
        if (column == "result" or str(column).startswith("result.")) and value is not None and value == value:
            items.append(f"{str(column)[7:] or 'result'} = {c.fmt(value) if c.finite(value) is not None else value}")
    return "; ".join(items)


def _measures(data: ResearchData) -> str:
    measures = data.measures
    rows = [[c.when(r["t"]), _s(r.get("name")), _s(r.get("version")), _result_text(r), _s(r.get("fork")),
             _s(r.get("commit"))[:12], _s(r.get("checkpoint_fingerprint"))]
            for _, r in measures.iterrows()] if not measures.empty else []
    return ('<section class="card"><h2>Measures</h2><p class="sub">Measurements written during the session, with the '
            'code and checkpoint in effect.</p>'
            + c.table(["time (UTC)", "measure", "version", "result", "fork", "code", "checkpoint"], rows,
                      time_columns=[0], empty="No measures in this session.") + "</section>")


def _welfare(data: ResearchData) -> str:
    welfare = data.welfare
    rows = [[c.when(r["t"]), _s(r.get("channel")), r.get("value"), _s(r.get("rule")), _s(r.get("action"))]
            for _, r in welfare.iterrows()] if not welfare.empty else []
    icon = c.badge(f"{len(rows)} welfare rule{'s' if len(rows) != 1 else ''} fired", "warning", "!") if rows else \
        c.badge("No welfare rule fired", "good", "✓")
    return (f'<section class="card"><h2>Welfare</h2><p class="sub">{icon}</p>'
            + c.table(["time (UTC)", "channel", "value", "rule", "what it did"], rows, numeric=[2], time_columns=[0],
                      empty="Nothing to report.") + "</section>")


# ------------------------------------------------------------------ development report
def development_report(data: ResearchData, identified: bool = False) -> str:
    """The HTML report across days: measures, daily summaries, latency, sessions, nights."""
    if not identified:
        data = pseudonymise(data)
    first, last = data.time_range()
    days = daily(data)
    body = [_header("Development report", "Across days",
                    f"{c.when(first)} – {c.when(last)} UTC · {len(days)} days · {len(data.sessions)} sessions",
                    data)]
    body.append(c.tiles([("Days", f"{len(days)}", "with any row"), ("Sessions", f"{len(data.sessions)}", ""),
                         ("Measurements", f"{len(data.measures)}", f"{data.measures['name'].nunique() if not data.measures.empty else 0} measures"),
                         ("Nights", f"{len(data.nights)}", "night rows"),
                         ("Welfare events", f"{len(data.welfare)}", "")]))
    body.append(_measure_trajectories(data))
    body.append(_daily_section(data, days))
    body.append(_sessions_table(data))
    body.append(_nights_table(data))
    body.append(_welfare(data))
    body.append(_record_card(data))
    body.append(_footer(data))
    return c.page("Development report", "".join(body))


def _day_t(day: str) -> float:
    return dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()


def _measure_trajectories(data: ResearchData) -> str:
    """Each measure's numeric result fields across days: one chart per field, one line per
    instrument version (at most three drawn), and the whole table below."""
    values = measure_values(data)
    if values.empty:
        return ('<section class="card"><h2>Measures across days</h2><p class="empty">No measures recorded.</p>'
                "</section>")
    charts = []
    for (name, column), part in values.groupby(["name", "field"], sort=True):
        versions = sorted({str(v) for v in part["version"].fillna("")})
        daily_means = part.groupby(["version", "day"], dropna=False)["value"].mean().reset_index()
        all_days = sorted(daily_means["day"].unique())
        x = [_day_t(day) for day in all_days]
        series = []
        for version in versions[:3]:
            mine = daily_means[daily_means["version"].fillna("").astype(str) == version].set_index("day")["value"]
            series.append((f"version {version}" if version else "no version", [mine.get(day, np.nan) for day in all_days]))
        note = " Only the first three versions are drawn; the table has all." if len(versions) > 3 else ""
        charts.append(c.line_chart(f"{name}: {column}", f"Mean per day of {len(part)} measurement"
                                   f"{'s' if len(part) != 1 else ''}; one line per version (a new version is a new "
                                   f"instrument).{note}", x, series, x_kind="day", height=180, points=True,
                                   width=HALF))
    table = development(data)
    rows = [[r.name, r.field, r.day, r.n, r.mean, r.min, r.max, r.versions, r.forks] for r in table.itertuples()]
    return ('<section class="card"><h2>Measures across days</h2><p class="sub">Each measure’s numeric results, day by '
            'day.</p><div class="grid2">' + "".join(charts) + "</div>"
            + c.table(["measure", "field", "day", "n", "mean", "min", "max", "versions", "forks"], rows,
                      numeric=[3, 4, 5, 6], scroll=True) + "</section>")


DAILY = (("day", "day"), ("rows", "rows"), ("heard_people", "heard (people)"), ("heard_media", "heard (films)"),
         ("said", "said"), ("actions", "actions"), ("markers", "markers"), ("sessions_begun", "sessions"),
         ("state_samples", "state samples"), ("mean_valence", "mean valence"), ("mean_arousal", "mean arousal"),
         ("asleep_fraction", "asleep (fraction)"))


def _daily_section(data: ResearchData, days: pd.DataFrame) -> str:
    """The day-by-day card: mean affect per day, median response latency per day, and the
    daily table."""
    parts = ['<section class="card"><h2>Day by day</h2>']
    if not days.empty and "mean_valence" in days:
        x = [_day_t(day) for day in days["day"]]
        parts.append(c.line_chart("Mean affect per day", "The mean of the day's state samples.", x,
                                  [("valence", days["mean_valence"].to_numpy(float)),
                                   ("arousal", days["mean_arousal"].to_numpy(float))], x_kind="day", height=170,
                                  points=True))
    delays = latency(data)
    answered = delays[delays["answered"]].copy()
    if not answered.empty:
        answered["day"] = utc(answered["last_heard_t"]).dt.strftime("%Y-%m-%d")
        per_day = answered.groupby("day")["latency_s"].median()
        parts.append(c.line_chart("Median response latency per day", "From a person's words to its next words to "
                                  "them, answered prompts only (analysis.latency).",
                                  [_day_t(d) for d in per_day.index], [("median latency (s)", per_day.to_numpy(float))],
                                  x_kind="day", height=170, points=True))
    shown = [(col, name) for col, name in DAILY if col in days]
    rows = [[row[col] for col, _ in shown] for _, row in days.iterrows()]
    parts.append(c.table([name for _, name in shown], rows, numeric=list(range(1, len(shown))), time_columns=[0],
                         scroll=True, empty="No rows."))
    parts.append("</section>")
    return "".join(parts)


def _sessions_table(data: ResearchData) -> str:
    rows = [[r.id, _s(r.title), _s(r.protocol), c.when(c.finite(r.started)), c.duration(c.finite(r.duration_s)),
             _s(r.participant_names), r.rows, "no" if r.learn is False else "yes"] for r in data.sessions.itertuples()] if not data.sessions.empty else []
    return ('<section class="card"><h2>Sessions</h2>'
            + c.table(["id", "title", "protocol", "began (UTC)", "length", "participants", "rows", "learned from"],
                      rows, numeric=[6], scroll=True, empty="No sessions.") + "</section>")


def _nights_table(data: ResearchData) -> str:
    nights = data.nights
    rows = [[c.when(r["t"]), _s(r.get("phase")), _s(r.get("summary")), _s(r.get("kept")),
             _s(r.get("checkpoint_fingerprint"))]
            for _, r in nights.iterrows()] if not nights.empty else []
    return ('<section class="card"><h2>Nights</h2>'
            + c.table(["time (UTC)", "phase", "summary", "kept", "checkpoint after"], rows, time_columns=[0],
                      scroll=True, empty="No nights recorded.") + "</section>")


# ------------------------------------------------------------------ the command
def write_session_report(root: Path, sid: str, out: Path, identified: bool = False,
                         allow_broken: bool = False) -> Path:
    """Write session ``sid``'s report to ``out`` (the record read, its chain walked first);
    the file."""
    data = load(root, session=sid, allow_broken=allow_broken)
    out.write_text(session_report(data, sid, identified=identified), encoding="utf-8")
    return out


def main(argv=None) -> int:
    """The command line (the module docstring): a session's report, the development report
    or the milestones."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.report",
                                     description="A self-contained HTML report of a research session, or across days.")
    parser.add_argument("session", nargs="?", help="the session's id (python -m brain.research sessions lists them)")
    parser.add_argument("--development", action="store_true", help="the report across days instead")
    parser.add_argument("--milestones", action="store_true",
                        help="milestones and trajectories by age instead (docs/research/milestones.md)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder (or a fork's)")
    parser.add_argument("--out", type=Path, default=None, help="the HTML file to write")
    parser.add_argument("--identified", action="store_true", help="show people's names (keep the file on the Spark)")
    parser.add_argument("--allow-broken", action="store_true", help="report even if the chain does not verify")
    parser.add_argument("--replay", action="store_true",
                        help="also write the session's replay beside the report (<out>.replay.html) and link it")
    args = parser.parse_args(argv)
    if not args.development and not args.milestones and not args.session:
        parser.error("give a session id, or --development, or --milestones")
    if args.milestones:
        from .milestones_report import milestones_report

        data = load(args.root, allow_broken=args.allow_broken)
        html = milestones_report(data, identified=args.identified)
        out = args.out or Path("milestones-report.html")
    elif args.development:
        data = load(args.root, allow_broken=args.allow_broken)
        html = development_report(data, identified=args.identified)
        out = args.out or Path("development-report.html")
    else:
        data = load(args.root, session=args.session, allow_broken=args.allow_broken)
        out = args.out or Path(f"{args.session}.html")
        href = ""
        if args.replay:
            from .replay import write_browser_replay
            replay = write_browser_replay(args.root, args.session, out.with_name(out.stem + ".replay.html"),
                                          identified=args.identified, allow_broken=args.allow_broken,
                                          report_href=out.name)
            href = replay.name
        html = session_report(data, args.session, identified=args.identified, replay_href=href)
    out.write_text(html, encoding="utf-8")
    print(data.verdict.describe())
    print(f"wrote {out} ({'identified' if args.identified else 'pseudonymised'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
