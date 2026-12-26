"""The study report: one offline page (and a markdown twin) per preregistered study.

    python -m brain.research.study studies/mirror-mark/plan.toml --root research --out study.html
    python -m brain.research.study mirror-mark-2027a --markdown study.md --explore more.toml

It is ``prereg.check_study`` written out: the registration (when, by whom, the plan's
SHA-256 and its text word for word, whether the file still matches, amendments); the
sessions included and excluded, each exclusion with the plan's reason; the confirmatory
results, each with its effect size, confidence interval, p-value (corrected as planned)
and verdict, drawn against the smallest effect of interest; the reliability of the blind
coding; exploratory results, apart and labelled as such; every deviation from the plan;
and the record's chain verdict and provenance. One file with no external resources, in
light or dark, like the session reports (``brain/research/_charts.py``). It names
people by pseudonym only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from . import _charts as c
from . import _rigour as rg
from .prereg import CONFIRMATORY, Result, StudyCheck, check_study
from .record import DEFAULT_ROOT

HALF = 470


def _n(value: Any, sign: bool = False) -> str:
    number = c.finite(value)
    if number is None:
        return "–"
    return f"{number:+.3g}" if sign else f"{number:.3g}"


def _p(value: Any) -> str:
    number = c.finite(value)
    if number is None:
        return "–"
    return f"{number:.2g}" if number < 0.001 else f"{number:.3f}"


def _ci(pair: Tuple[float, float]) -> str:
    return f"[{_n(pair[0])}, {_n(pair[1])}]"


VERDICT = {"supported": ("good", "✓"), "not supported": ("info", "–"), "not tested": ("warning", "!")}


# ------------------------------------------------------------------ charts
def estimate_chart(result: Result) -> str:
    """The estimate and its interval on one axis, with the smallest effect of interest
    (dashed, ±) and zero: whether the effect is there, and whether it matters."""
    h = result.hypothesis
    stat, size = h.minimum
    estimate, ci = ((result.difference, result.difference_ci) if stat == "difference"
                    else (result.effect, result.effect_ci))
    numbers = [v for v in (estimate, *ci) if c.finite(v) is not None]
    if not numbers:
        return '<p class="empty">No estimate: the hypothesis could not be tested.</p>'
    lo, hi = min(numbers + [-size, 0.0]), max(numbers + [size, 0.0])
    pad = (hi - lo) * 0.08 or 1.0
    frame = c.Frame(height=86, width=HALF, left=16, right=16, top=26, bottom=26)
    frame.x0, frame.x1 = lo - pad, hi + pad
    y = (frame.plot_top + frame.plot_bottom) / 2
    parts = [f'<line class="axisline" x1="{frame.plot_left:.1f}" x2="{frame.plot_right:.1f}" y1="{frame.plot_bottom:.1f}" '
             f'y2="{frame.plot_bottom:.1f}"/>']
    ticks = [t for t in c.nice_ticks(frame.x0, frame.x1, 5) if frame.x0 <= t <= frame.x1]
    for tick in ticks:
        x = frame.x(tick)
        parts.append(f'<line class="gridline" x1="{x:.1f}" x2="{x:.1f}" y1="{frame.plot_top:.1f}" '
                     f'y2="{frame.plot_bottom:.1f}"/>')
        parts.append(f'<text x="{x:.1f}" y="{frame.plot_bottom + 16:.1f}" text-anchor="middle">{c.esc(c.fmt(tick))}</text>')
    zero = frame.x(0.0)
    parts.append(f'<line class="axisline" x1="{zero:.1f}" x2="{zero:.1f}" y1="{frame.plot_top - 4:.1f}" '
                 f'y2="{frame.plot_bottom:.1f}"/>')
    shown = [size] if h.direction == "greater" else [-size] if h.direction == "less" else [-size, size]
    for value in shown:
        x = frame.x(value)
        parts.append(f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="{frame.plot_top - 8:.1f}" y2="{frame.plot_bottom:.1f}"/>')
        parts.append(f'<text class="ink" x="{x:.1f}" y="{frame.plot_top - 12:.1f}" text-anchor="middle">'
                     f'{c.esc(("+" if value > 0 else "") + c.fmt(value))}</text>')
    if all(c.finite(v) is not None for v in ci):
        x0, x1 = frame.x(ci[0]), frame.x(ci[1])
        parts.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--s1)" stroke-width="2"/>')
        for x in (x0, x1):
            parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y - 6:.1f}" y2="{y + 6:.1f}" stroke="var(--s1)" stroke-width="2"/>')
    if c.finite(estimate) is not None:
        parts.append(f'<g class="mark" tabindex="0" data-tip="{c.esc(stat)} {c.esc(_n(estimate))}\n{c.esc(f"{result.ci_level:.0%}")} '
                     f'interval {c.esc(_ci(ci))}\nsmallest effect of interest {c.esc(c.fmt(size))}">'
                     f'<circle class="hit" cx="{frame.x(estimate):.1f}" cy="{y:.1f}" r="11" fill="transparent"/>'
                     f'<circle class="shape" cx="{frame.x(estimate):.1f}" cy="{y:.1f}" r="5" fill="var(--s1)" '
                     f'stroke="var(--surface)" stroke-width="2"/></g>')
    return (f'<figure class="chart"><figcaption><div class="title">{c.esc(stat)}: estimate and '
            f'{c.esc(f"{result.ci_level:.0%}")} interval</div><p class="sub">Dashed: the smallest effect of interest '
            f'({c.esc(stat)} {c.esc(c.fmt(size))}); the solid line is zero.</p></figcaption>'
            f'<svg class="plot" viewBox="0 0 {HALF} {frame.height}" role="img" aria-label="{c.esc(h.id)} estimate">'
            f'{"".join(parts)}</svg>'
            f'{c.table_view(["", stat], [["estimate", estimate], ["interval low", ci[0]], ["interval high", ci[1]], ["smallest of interest", size]], numeric=[1])}'
            f'</figure>')


def values_chart(result: Result) -> str:
    """Every value that went into the test: one column per condition, a session's two
    values joined when the design pairs them, the means as bars."""
    h = result.hypothesis
    groups = [(h.a, [v for _, v in result.a]), (h.b, [v for _, v in result.b])]
    every = [v for _, values in groups for v in values]
    if not every:
        return ""
    lo, hi = min(every + [0.0]), max(every)
    ticks = c.nice_ticks(lo, hi if hi > lo else lo + 1, 4)
    frame = c.Frame(height=200, width=HALF, left=48, right=24, top=14, bottom=28)
    frame.y0, frame.y1 = min(ticks[0], lo), max(ticks[-1], hi)
    frame.x0, frame.x1 = -0.5, 1.5
    parts = [c._y_axis(frame, ticks),
             f'<line class="axisline" x1="{frame.plot_left:.1f}" x2="{frame.plot_right:.1f}" y1="{frame.plot_bottom:.1f}" '
             f'y2="{frame.plot_bottom:.1f}"/>']
    xs = {h.a: frame.x(0), h.b: frame.x(1)}
    for name, x in xs.items():
        parts.append(f'<text class="ink" x="{x:.1f}" y="{frame.plot_bottom + 18:.1f}" text-anchor="middle">{c.esc(name)}</text>')
    def jitter(i: int) -> float:                 # equal values side by side, not on top of each other
        return ((i % 7) - 3) * 3.0

    if h.design == "paired":
        for i, (_, va, vb) in enumerate(result.pairs):
            parts.append(f'<line x1="{xs[h.a] + jitter(i):.1f}" x2="{xs[h.b] + jitter(i):.1f}" y1="{frame.y(va):.1f}" '
                         f'y2="{frame.y(vb):.1f}" stroke="var(--axis)" stroke-width="1"/>')
    for k, (name, values) in enumerate(groups):
        x = xs[name]
        for i, value in enumerate(values):
            parts.append(f'<circle cx="{x + jitter(i):.1f}" cy="{frame.y(value):.1f}" r="4" fill="{c.slot(k)}" '
                         f'fill-opacity="0.75" stroke="var(--surface)" stroke-width="1"/>')
        if values:
            mean = sum(values) / len(values)
            parts.append(f'<g class="mark" tabindex="0" data-tip="{c.esc(name)}: mean {c.esc(_n(mean))}\n'
                         f'{len(values)} value(s)"><rect class="hit" x="{x - 30:.1f}" y="{frame.y(mean) - 8:.1f}" '
                         f'width="60" height="16" fill="transparent"/><line class="shape" x1="{x - 24:.1f}" '
                         f'x2="{x + 24:.1f}" y1="{frame.y(mean):.1f}" y2="{frame.y(mean):.1f}" stroke="var(--ink)" '
                         f'stroke-width="2"/></g>')
    unit = "session" if h.unit == "session" else "window"
    rows = ([[key, va, vb] for key, va, vb in result.pairs] if h.design == "paired"
            else [[key, v, None] for key, v in result.a] + [[key, None, v] for key, v in result.b])
    return (f'<figure class="chart"><figcaption><div class="title">The values tested</div><p class="sub">One dot per '
            f'{unit}{" (a session’s two conditions joined)" if h.design == "paired" else ""}, set a little apart '
            f'where values are equal; the short bar is the mean.</p></figcaption>'
            f'{c.legend([(h.a, c.slot(0)), (h.b, c.slot(1))], kind="dot")}'
            f'<svg class="plot" viewBox="0 0 {HALF} {frame.height}" role="img" aria-label="{c.esc(h.id)} values">'
            f'{"".join(parts)}</svg>{c.table_view(["session", h.a, h.b], rows, numeric=[1, 2])}</figure>')


# ------------------------------------------------------------------ sections
def _result_card(result: Result) -> str:
    """One hypothesis's card: its verdict, whether it is confirmatory or exploratory, the
    prediction, measure and design, the values, the difference and effect size with their
    intervals, the test and its p, the smallest effect of interest, and its two charts."""
    h = result.hypothesis
    status, icon = VERDICT.get(result.verdict, ("info", "i"))
    label = c.badge(result.verdict, status, icon)
    kind = (c.badge("Confirmatory: registered before the data", "good", "✓") if result.label == CONFIRMATORY
            else c.badge("Exploratory: not preregistered", "warning", "!"))
    sided = {"greater": "one-sided (b > a)", "less": "one-sided (b < a)"}.get(h.direction, "two-sided")
    rows = [["prediction", f"{h.prediction()}  ({sided}, alpha {h.alpha:g})"],
            ["measure", h.measure.describe()],
            ["design", f"{h.design}, one value per {h.unit}" + (" (pairs of conditions within a session)"
                                                                 if h.design == "paired" else "")],
            ["values", f"{h.a}: n {result.n_a}, mean {_n(result.mean_a)}; {h.b}: n {result.n_b}, mean {_n(result.mean_b)}"],
            ["difference (b − a)", f"{_n(result.difference, True)} {_ci(result.difference_ci)}"],
            [result.effect_name or "effect", f"{_n(result.effect)} {_ci(result.effect_ci)}"]]
    if result.cliffs_delta is not None and result.effect_name != "cliffs_delta":
        rows.append(["Cliff's delta", _n(result.cliffs_delta)])
    test = ("sign-flip permutation test of the per-session differences" if h.design == "paired"
            else "permutation test of the difference of means (analysis.compare)")
    rows.append(["p", f"{_p(result.p)} — {test}, "
                 + ("exact: every sign pattern" if result.exact else f"{result.permutations:,} permutations, seed {h.seed}")])
    if c.finite(result.p_adjusted) is not None and abs(result.p_adjusted - result.p) > 1e-12:
        rows.append(["corrected p", _p(result.p_adjusted)])
    rows.append(["smallest effect of interest", result.minimum or "–"])
    if result.note:
        rows.append(["note", result.note])
    if result.problems:
        rows.append(["could not test", "; ".join(result.problems)])
    rows.append(["from", result.source])
    charts = estimate_chart(result) + values_chart(result) if result.verdict != "not tested" else ""
    return (f'<div class="hypothesis"><h3>{c.esc(h.id)} <span class="badges" style="display:inline-flex">{label}{kind}'
            f'</span></h3><p>{c.esc(h.statement)}</p>{c.table(["", ""], rows)}'
            f'<div class="grid2">{charts}</div></div>')


def _registration(check: StudyCheck) -> str:
    """The registration card: when and by whom the plan was sealed, where in the record, its
    SHA-256 and whether the file still matches, the protocols' and coding schemes' digests,
    the amendments, and the registered plan word for word."""
    reg, plan = check.registration, check.plan
    rows = [["study", plan.study], ["registered", f"{reg.when} by {reg.who or '–'}"],
            ["in the record", f"{reg.record}, seq {reg.seq}, row hash {reg.hash}"],
            ["plan SHA-256", reg.sha256 + ("" if reg.intact() else "  (THE TEXT DOES NOT MATCH IT)")]]
    if check.file_matches is not None:
        rows.append(["plan file", f"{check.plan_path}: " + ("unchanged since registration" if check.file_matches
                                                             else f"CHANGED since registration (now {check.file_sha256})")])
    for ref, known in (reg.data.get("protocols") or {}).items():
        rows.append([f"protocol {ref}", f"{known['ident']}, file SHA-256 {known['sha256']}" if known
                     else "no file found at registration"])
    for sid, sha in (reg.data.get("schemes") or {}).items():
        rows.append([f"coding scheme {sid}", f"SHA-256 {sha}"])
    rows.append(["authors", ", ".join(plan.authors) or "–"])
    amendments = [[r.seq, r.when, r.who, r.sha256[:16] + "…", r.data.get("rationale", "")] for r in check.amendments]
    diff = (f'<details><summary class="sub">What changed in the file since registration</summary><pre class="mono">'
            f'{c.esc(chr(10).join(check.file_diff))}</pre></details>') if check.file_diff else ""
    return ('<section class="card"><h2>Registration</h2><p class="sub">The plan was sealed into the record before '
            'the study’s first session; the analysis below is the registered text’s, read back from the record.</p>'
            + c.table(["", ""], rows)
            + ('<h3 class="sub" style="margin-top:12px">Amendments</h3>'
               + c.table(["seq", "when (UTC)", "by", "plan SHA-256", "why"], amendments) if amendments else "")
            + f'<details><summary class="sub">The registered plan, word for word</summary><pre class="mono">'
              f'{c.esc(reg.plan_text)}</pre></details>{diff}</section>')


def _sessions(check: StudyCheck) -> str:
    """The sessions card: every session considered, whether it named the study, its
    condition windows, and whether it was included (and if not why), with the exclusion
    rules as registered."""
    plan = check.plan
    conditions = list(plan.conditions)
    rows, classes = [], []
    for status in check.sessions:
        windows = ", ".join(f"{cid} {len(status.units.get(cid, []))}" for cid in conditions) if status.units else "–"
        rows.append([status.key, c.when(status.started), status.protocol, "yes" if status.named else "by protocol",
                     windows, "included" if status.included else "excluded",
                     "; ".join(status.excluded + status.notes)])
        classes.append("" if status.included else "marker")
    note = (f"Membership: {'every session of the plan’s protocols begun after registration' if plan.membership == 'protocol' else 'sessions whose session file names the study (meta.prereg)'}. "
            f"Planned: {plan.planned_sessions} usable sessions. Stopping rule: {plan.stopping}")
    rules = [[e.rule, e.reason] for e in plan.exclusions]
    notes = "".join(f"<li>{c.esc(n)}</li>" for n in check.notes)
    return (f'<section class="card"><h2>Sessions</h2><p class="sub">{c.esc(note)}</p>'
            + c.table(["session", "began (UTC)", "protocol", "names the study", "windows", "", "why"], rows,
                      time_columns=[1], row_classes=classes, scroll=True, empty="No session belongs to the study yet.")
            + '<h3 class="sub" style="margin-top:12px">Exclusion rules, as registered</h3>'
            + c.table(["rule", "reason"], rules, empty="The plan has no exclusion rules.")
            + (f'<ul class="sub">{notes}</ul>' if notes else "") + "</section>")


def _reliability(check: StudyCheck) -> str:
    """The card on the blind coding's reliability: each code's planned statistic, alpha and
    kappa, against what the plan asks."""
    if not check.reliability:
        return ""
    least = check.plan.coding.min_reliability
    rows = []
    for item in check.reliability:
        kappa = (f"Cohen {_n(item.cohen)}" if item.cohen is not None else
                 f"Fleiss {_n(item.fleiss)}" if item.fleiss is not None else "–")
        meets = "–" if least is None else ("yes" if c.finite(item.value) is not None and item.value >= least else "NO")
        rows.append([f"{item.scheme}.{item.code}", f"{item.statistic} {_n(item.value)} {_ci(item.ci)}",
                     f"{_n(item.alpha)} {_ci(item.alpha_ci)}", kappa, _n(item.agreement), item.coded,
                     ", ".join(item.coders), f"{item.disagreements} ({item.unresolved} open)", meets])
    return ('<section class="card"><h2>Reliability of the blind coding</h2><p class="sub">Coders judged segments '
            'without knowing the condition or the session. Krippendorff’s alpha uses every judgement (nominal codes; '
            'interval for counts); Cohen’s kappa is for two coders, Fleiss’ kappa for three or more on segments all '
            f'coded. Intervals: {check.plan.ci:.0%} bootstrap over segments.'
            + (f' The plan asks for at least {least:g}.' if least is not None else "") + '</p>'
            + c.table(["code", "planned statistic", "Krippendorff’s alpha", "kappa", "agreement", "segments (2+ coders)",
                       "coders", "disagreements", "meets the plan"], rows, numeric=[5], scroll=True)
            + "</section>")


def _deviations(check: StudyCheck) -> str:
    if not check.deviations:
        return ('<section class="card"><h2>Deviations from the plan</h2><p class="sub">'
                + c.badge("None: the study ran as registered", "good", "✓") + "</p></section>")
    items = "".join(f"<li>{c.esc(d)}</li>" for d in check.deviations)
    return (f'<section class="card"><h2>Deviations from the plan</h2><p class="sub">'
            f'{c.badge(f"{len(check.deviations)} deviation(s)", "warning", "!")} Each is said here so a reader can '
            f'weigh the results with it.</p><ul>{items}</ul></section>')


def _provenance(check: StudyCheck) -> str:
    """The record card of the session report (``report._record_card``) for the study's
    sessions in the life's record (pseudonymised), with the verdicts of the forks' records."""
    from .analysis import BrokenRecord, load
    from .export import pseudonymise
    from .report import _record_card

    records = check.records
    others = [[label, verdict.describe()] for label, verdict in check.verdicts.items() if label != records.label(records.main)]
    main_ids = [s.id for s in check.included if s.root == records.main]
    window = {"session": main_ids} if main_ids else {"start": check.registration.t - 1,
                                                     "end": check.registration.t + 1}
    try:
        data = load(records.main, allow_broken=True, **window)
    except BrokenRecord:                                     # pragma: no cover - allow_broken
        return ""
    extra = ('<h3 class="sub" style="margin-top:12px">The forks’ records</h3>'
             + c.table(["record", "chain"], others)) if others else ""
    return _record_card(pseudonymise(data), extra)


def _header(check: StudyCheck) -> str:
    """The report's header: the study's title, and badges for the chain, registration before
    every session, the plan file, and deviations."""
    plan, reg = check.plan, check.registration
    intact = all(v.ok for v in check.verdicts.values())
    badges = [c.badge("Chain intact" if intact else "Chain BROKEN", "good" if intact else "critical", "✓" if intact else "✕")]
    before = not any(r.startswith("before registration") for s in check.sessions for r in s.excluded)
    badges.append(c.badge("Registered before every session" if before else "Sessions before registration",
                          "good" if before else "critical", "✓" if before else "✕"))
    if check.file_matches is not None:
        badges.append(c.badge("Plan file unchanged" if check.file_matches else "Plan file changed since registration",
                              "good" if check.file_matches else "warning", "✓" if check.file_matches else "!"))
    badges.append(c.badge(f"{len(check.deviations)} deviation(s)" if check.deviations else "No deviations",
                          "warning" if check.deviations else "good", "!" if check.deviations else "✓"))
    badges.append(c.badge("Pseudonymised", "info", "P"))
    meta = (f"{plan.study} · registered {reg.when} · {len(check.included)} of {plan.planned_sessions} planned sessions "
            f"analysed · {len(check.excluded)} excluded")
    return (f'<header class="top"><div><div class="eyebrow">Preregistered study</div><h1>{c.esc(plan.title)}</h1>'
            f'<p class="meta">{c.esc(meta)}</p><div class="badges">{"".join(badges)}</div></div>'
            f'<button id="theme" type="button" aria-label="Switch between light and dark">Dark</button></header>')


STYLE = """
.hypothesis { border-top: 1px solid var(--grid); padding-top: 10px; margin-top: 14px; }
.hypothesis:first-of-type { border-top: 0; margin-top: 4px; }
.hypothesis h3 { font-size: 15px; margin: 0 0 4px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
pre.mono { white-space: pre-wrap; background: var(--wash); border-radius: 8px; padding: 10px 12px; }
section.exploratory { border-style: dashed; }
"""


def html_report(check: StudyCheck) -> str:
    """The study report as one self-contained HTML page."""
    if check.fatal:
        body = (f'<header class="top"><div><div class="eyebrow">Preregistered study</div><h1>Cannot report</h1>'
                f'<p class="meta">{c.esc(check.fatal)}</p></div></header>')
        return c.page("Study report", body)
    plan = check.plan
    supported = sum(1 for r in check.confirmatory if r.verdict == "supported")
    worst = min((r.value for r in check.reliability if c.finite(r.value) is not None), default=None)
    body = [_header(check), c.tiles([
        ("Hypotheses", f"{supported} of {len(check.confirmatory)}", "supported, as registered"),
        ("Sessions", f"{len(check.included)} / {plan.planned_sessions}", "analysed / planned"),
        ("Excluded", f"{len(check.excluded)}", "by the plan's rules"),
        ("Coding", _n(worst) if worst is not None else "–", "lowest reliability" if worst is not None else "no coding"),
        ("Deviations", f"{len(check.deviations)}", "listed below"),
        ("Exploratory", f"{len(check.exploratory)}", "kept apart")])]
    body.append(_registration(check))
    body.append(_sessions(check))
    correction = {"holm": "Holm’s step-down correction", "bonferroni": "Bonferroni’s correction",
                  "none": "no correction"}[plan.correction]
    body.append(f'<section class="card"><h2>Confirmatory results</h2><p class="sub">Each hypothesis tested exactly as '
                f'registered, on the sessions above. p-values across the {len(check.confirmatory)} hypotheses: '
                f'{c.esc(correction)} (a hypothesis that could not be tested counts as p = 1). Intervals: '
                f'{plan.ci:.0%}, percentile bootstrap ({plan.bootstrap:,} draws).</p>'
                + "".join(_result_card(r) for r in check.confirmatory) + "</section>")
    body.append(_reliability(check))
    if check.exploratory:
        body.append('<section class="card exploratory"><h2>Exploratory results</h2><p class="sub">'
                    + c.badge("Not preregistered", "warning", "!")
                    + ' These questions were asked after the plan was registered, or after the data were in. They can '
                    'suggest the next study; they do not confirm anything, and their p-values are not corrected for '
                    'how many such questions were asked.</p>'
                    + "".join(_result_card(r) for r in check.exploratory) + "</section>")
    body.append(_deviations(check))
    body.append(_provenance(check))
    code = rg_provenance()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body.append(f'<footer>Generated {c.esc(now)} by brain.research.study from the record folder '
                f'“{c.esc(check.records.main.name)}”; analysis code {c.esc((code.get("commit") or "unknown")[:12])}'
                f'{" (uncommitted changes)" if code.get("dirty") else ""}. Every number is computed from the record as '
                f'docs/research/rigour.md describes. Times are UTC. People are named by pseudonym.</footer>')
    html = c.page(f"{plan.title} — study report", "".join(body))
    return html.replace("</style>", STYLE + "</style>", 1)


def rg_provenance():
    """The analysis code's provenance (``record.provenance``), for the report's footer."""
    from .record import provenance

    return provenance()


def markdown_report(check: StudyCheck) -> str:
    """The same report as markdown, for a lab notebook or a paper's supplement."""
    if check.fatal:
        return f"# Study report\n\nCannot report: {check.fatal}\n"
    plan, reg = check.plan, check.registration
    out = [f"# {plan.title}", "", f"Preregistered study `{plan.study}`. Registered {reg.when} by {reg.who or '–'} "
           f"(record {reg.record}, seq {reg.seq}, row hash `{reg.hash}`); plan SHA-256 `{reg.sha256}`."]
    if check.file_matches is not None:
        out.append(f"The plan file `{check.plan_path}` is " + ("unchanged since registration." if check.file_matches
                                                              else "**changed since registration**; the registered plan is used."))
    out += ["", "## Record", ""] + [f"- {label}: {v.describe()}" for label, v in check.verdicts.items()]
    out += ["", "## Sessions", "", f"{len(check.included)} included, {len(check.excluded)} excluded; "
            f"{plan.planned_sessions} planned. Stopping rule: {plan.stopping}", "",
            "| session | began (UTC) | protocol | status | why |", "|---|---|---|---|---|"]
    for s in check.sessions:
        why = "; ".join(s.excluded + s.notes).replace("|", "/")
        out.append(f"| {s.key} | {c.when(s.started)} | {s.protocol} | {'included' if s.included else 'excluded'} | {why} |")
    for title, results in (("Confirmatory results", check.confirmatory), ("Exploratory results (not preregistered)",
                                                                           check.exploratory)):
        if not results:
            continue
        out += ["", f"## {title}", "", "| hypothesis | prediction | verdict | difference [CI] | effect [CI] | p | corrected p |",
                "|---|---|---|---|---|---|---|"]
        for r in results:
            h = r.hypothesis
            out.append(f"| {h.id} | {h.prediction()} ({h.design}, {h.direction}) | {r.verdict} | "
                       f"{_n(r.difference, True)} {_ci(r.difference_ci)} | {r.effect_name} {_n(r.effect)} {_ci(r.effect_ci)} | "
                       f"{_p(r.p)} | {_p(r.p_adjusted)} |")
        out.append("")
        out += [f"- **{r.hypothesis.id}**: {r.hypothesis.statement} {r.minimum}" + (f" ({r.source})" if
                                                                                    r.label != CONFIRMATORY else "")
                for r in results]
    if check.reliability:
        out += ["", "## Reliability of the blind coding", "", "| code | statistic [CI] | Krippendorff's alpha [CI] | "
                "agreement | segments | disagreements (open) |", "|---|---|---|---|---|---|"]
        for item in check.reliability:
            out.append(f"| {item.scheme}.{item.code} | {item.statistic} {_n(item.value)} {_ci(item.ci)} | "
                       f"{_n(item.alpha)} {_ci(item.alpha_ci)} | {_n(item.agreement)} | {item.coded} | "
                       f"{item.disagreements} ({item.unresolved}) |")
    out += ["", "## Deviations from the plan", ""] + ([f"- {d}" for d in check.deviations] or ["None."])
    out += ["", "## The registered plan", "", "```toml", reg.plan_text.rstrip(), "```", ""]
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: check the study (``prereg.check_study``) and write its report as
    HTML and markdown."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.study",
                                     description="The report of a preregistered study (offline HTML, and markdown).")
    parser.add_argument("plan", help="the plan file, or the study's id")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the life's record")
    parser.add_argument("--experiments", type=Path, default=None,
                        help="the forks' folder (default: the forks' records in <root>/experiments/, where "
                             "the record's writer keeps them, and in experiments/ beside the record)")
    parser.add_argument("--record", type=Path, action="append", help="another record to include (repeatable)")
    parser.add_argument("--explore", type=Path, action="append", default=[], help="further hypotheses, exploratory")
    parser.add_argument("--allow-broken", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="the HTML file (default <study>-study.html)")
    parser.add_argument("--markdown", type=Path, default=None, help="also write the report as markdown")
    args = parser.parse_args(argv)
    records = rg.Records.find(args.root, experiments=args.experiments or True, extra=args.record or ())
    check = check_study(args.plan, records, explore=args.explore, allow_broken=args.allow_broken)
    name = check.plan.study if check.plan else "study"
    out = args.out or Path(f"{name}-study.html")
    out.write_text(html_report(check), encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(markdown_report(check), encoding="utf-8")
    print(f"wrote {out}" + (f" and {args.markdown}" if args.markdown else "")
          + (f": {check.fatal}" if check.fatal else f": {len(check.deviations)} deviation(s)"))
    return 1 if check.fatal else 0


if __name__ == "__main__":
    sys.exit(main())
