"""Preregistration: a study's hypotheses and analysis, written down and sealed into the
record before its first session, then run exactly as written.

    python -m brain.research.prereg validate studies/mirror-mark/plan.toml
    python -m brain.research.prereg register studies/mirror-mark/plan.toml --who R01
    python -m brain.research.prereg show mirror-mark-2027a
    python -m brain.research.prereg check studies/mirror-mark/plan.toml [--explore more.toml]

A **plan** is a TOML file (``docs/research/rigour.md`` has the whole format and a worked
example for the mirror mark test): the study's id, title and the protocols it runs; its
conditions (a part of a session, picked out by the rows that open and close it, or whole
sessions picked by what their session file says); its hypotheses, each with its primary
measure, the two conditions compared, the design (between or paired), the predicted
direction, alpha and the smallest effect of interest; and the analysis plan: which
sessions belong to the study, exclusion rules, the planned number of sessions (the
stopping rule) and how the p-values of several hypotheses are corrected.

**Registering** writes a ``prereg`` row into the record holding the plan's SHA-256 and
its full text (a plan is not personal data: it names people by pseudonym only, and
``register`` refuses one that names anyone in the participants registry). It is refused
once a session names the study, so a registration always comes before the study's data.
A changed plan is registered as an amendment (``--amend "why"``); once sessions have
begun, an amendment's analyses are exploratory.

**Checking** (``check_study``) finds the registration in effect before the study's first
session, takes the plan's text from the record (not from the file, which may have
changed: that is a deviation), and finds the study's sessions: every session running one
of its protocols that began after the registration (``membership = "protocol"``, the
default: nothing to tag, nothing to choose afterwards), or only sessions whose session
file names the study (``meta.prereg``; ``membership = "named"``). A session that names
the study but began before its registration (by the record's own order, and by the
clock) is caught and left out. Exclusion rules and the stopping rule are applied as
written, and each hypothesis is tested exactly as the plan says, with
``analysis.compare`` (between conditions) or a sign-flip permutation test of per-session
differences (paired): effect sizes, bootstrap confidence intervals, p-values corrected as
planned, and a verdict. These results are **confirmatory**. Everything else asked of the
data — an amendment's hypotheses, ``--explore`` files, ``explore()`` — is labelled
**exploratory**. Deviations from the plan are listed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import itertools
import json
import math
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import _rigour as rg
from .analysis import cliffs_delta, compare, hedges_g, read_registry
from .record import DEFAULT_ROOT, Verdict

PathLike = Union[str, Path]

STUDY = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,31}$")
PSEUDONYM = re.compile(r"^[A-Z][0-9]{2,}$")
DIRECTIONS = ("greater", "less", "two-sided")
DESIGNS = ("between", "paired")
UNITS = ("session", "window")
AGGREGATES = ("mean", "median", "sum", "min", "max", "first", "last", "count", "any")
CORRECTIONS = ("holm", "bonferroni", "none")
MEMBERSHIP = ("protocol", "named")
#: The effect sizes a smallest effect of interest can be given in, by design.
EFFECTS = {"between": ("difference", "hedges_g", "cliffs_delta"), "paired": ("difference", "dz")}
#: Exclusion rules and what each takes.
RULES = {
    "ended_early": "the session did not end with the expected reason (expected = \"done\" by default)",
    "welfare": "a welfare rule fired during the session (actions = [...] narrows which)",
    "min_duration": "the session lasted fewer than seconds = N",
    "missing_condition": "a condition (conditions = [...], default: every condition a hypothesis compares) has no window",
    "min_rows": "fewer than n = N rows of kind = \"...\" (where = {...}) were written in the session",
}
CONFIRMATORY, EXPLORATORY = "confirmatory", "exploratory"


class PlanError(ValueError):
    """A plan that cannot be registered or run, with every problem found in it."""

    def __init__(self, problems: Sequence[str], path: str = ""):
        self.problems = list(problems)
        self.path = path
        count = len(self.problems)
        super().__init__(f"{path + ': ' if path else ''}{count} problem{'s' if count != 1 else ''}:\n"
                         + "\n".join(f"  - {p}" for p in self.problems))


# ------------------------------------------------------------------ the plan
@dataclass
class Measure:
    """A number per window: an aggregate of a field of the rows of one kind in it, or the
    coders' agreed value of a code (``coding``) over the segments in it."""

    kind: str = ""
    where: Dict[str, Any] = field(default_factory=dict)
    field: str = ""
    aggregate: str = "mean"
    coding: str = ""
    code: str = ""
    value: Optional[str] = None

    def describe(self) -> str:
        """The measure in words, as the plan's validation and report say it."""
        if self.coding:
            what = f"code {self.code}" + (f" = {self.value!r}" if self.value is not None else "")
            return f"{self.aggregate} of the coders' agreed {what} (scheme {self.coding}) over the segments in each window"
        rows = rg.Match(self.kind, self.where).describe()
        if self.aggregate == "count":
            return f"number of {rows} rows"
        if self.aggregate == "any":
            return f"1 if any {rows} row" + (f" has {self.field} true" if self.field else "") + ", else 0"
        return f"{self.aggregate} of {self.field} in {rows} rows"

    def as_dict(self) -> Dict[str, Any]:
        """The measure as the plan writes it (only the fields it uses)."""
        if self.coding:
            out = {"coding": self.coding, "code": self.code, "aggregate": self.aggregate}
            if self.value is not None:
                out["value"] = self.value
            return out
        out = {"kind": self.kind, "aggregate": self.aggregate}
        if self.where:
            out["where"] = self.where
        if self.field:
            out["field"] = self.field
        return out

    def of_rows(self, rows: Sequence[Dict[str, Any]]) -> Optional[float]:
        """This measure over the rows of one window (None when it has no value there)."""
        match = rg.Match(self.kind, self.where)
        chosen = [row for row in rows if match(row)]
        if self.aggregate == "count":
            return float(len(chosen))
        values = []
        for row in chosen:
            value = rg.get_path(row.get("data") or {}, self.field) if self.field else True
            number = _number(value)
            if number is not None:
                values.append(number)
        return aggregate(values, self.aggregate)


def _number(value: Any) -> Optional[float]:
    if rg.missing(value) or value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    return None


def aggregate(values: Sequence[float], how: str) -> Optional[float]:
    """``values`` reduced as ``how`` says (one of ``AGGREGATES``). ``count`` and ``any``
    have a value even with no values (0); every other aggregate of nothing is ``None``."""
    if how == "count":
        return float(len(values))
    if how == "any":
        return float(any(v != 0 for v in values))
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return float({"mean": np.mean, "median": np.median, "sum": np.sum, "min": np.min, "max": np.max,
                  "first": lambda a: a[0], "last": lambda a: a[-1]}[how](array))


@dataclass
class Condition:
    """Where a condition happens: in sessions whose session file holds ``session``'s
    values (dotted paths: ``meta.condition``, ``protocol``), within ``window`` (the whole
    session when it has no anchor)."""

    id: str
    description: str = ""
    session: Dict[str, Any] = field(default_factory=dict)
    window: rg.Window = field(default_factory=rg.Window)

    def selects(self, info: Dict[str, Any]) -> bool:
        """Whether a session's file (``info``) holds every value this condition's
        ``session`` asks for."""
        for key, expected in self.session.items():
            value = rg.get_path(info, key)
            if rg.missing(value) or not rg._same(expected, value):
                return False
        return True

    def describe(self) -> str:
        """Where the condition happens, in words: its window, and which sessions."""
        parts = [self.window.describe()]
        if self.session:
            parts.append("in sessions with " + ", ".join(f"{k} = {v!r}" for k, v in self.session.items()))
        return "; ".join(parts)


@dataclass
class Hypothesis:
    """One hypothesis as registered: its primary measure, the two conditions compared (``b``
    against ``a``), the design, the predicted direction, alpha, the smallest effect of
    interest (``(effect size, value)``), the unit analysed, and the permutation test's draws
    and seed."""

    id: str
    statement: str
    measure: Measure
    a: str
    b: str
    design: str = "between"
    direction: str = "greater"
    alpha: float = 0.05
    minimum: Tuple[str, float] = ("difference", 0.0)
    unit: str = "session"
    permutations: int = 10_000
    seed: int = 0

    def as_dict(self) -> Dict[str, Any]:
        """The hypothesis as the plan writes it."""
        return {"id": self.id, "statement": self.statement, "measure": self.measure.as_dict(),
                "compare": {"a": self.a, "b": self.b}, "design": self.design, "direction": self.direction,
                "alpha": self.alpha, "minimum_effect": {self.minimum[0]: self.minimum[1]}, "unit": self.unit,
                "permutations": self.permutations, "seed": self.seed}

    def prediction(self) -> str:
        """What it predicts, in symbols: ``b > a``, ``b < a`` or ``b ≠ a``."""
        return {"greater": f"{self.b} > {self.a}", "less": f"{self.b} < {self.a}",
                "two-sided": f"{self.b} ≠ {self.a}"}[self.direction]


@dataclass
class Exclusion:
    """One exclusion rule of the plan (``RULES``): the rule, why, and what it takes."""

    rule: str
    reason: str
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CodingPlan:
    """The plan's blind coding: the schemes' files (relative to the plan), the reliability
    statistic, the reliability required (``None``: none), and how many coders a segment
    needs."""

    schemes: List[str] = field(default_factory=list)       # scheme files, relative to the plan
    statistic: str = "krippendorff"
    min_reliability: Optional[float] = None
    min_coders: int = 2


@dataclass
class Plan:
    """A parsed, checked plan: the study, its conditions and hypotheses, and its analysis
    plan (membership, stopping rule, exclusions, correction, confidence level, bootstrap
    draws, coding), with the text it was read from and that text's SHA-256."""

    study: str
    title: str
    protocols: List[str]
    conditions: Dict[str, Condition]
    hypotheses: List[Hypothesis]
    authors: List[str] = field(default_factory=list)
    summary: str = ""
    description: str = ""
    membership: str = "protocol"
    planned_sessions: int = 0
    stopping: str = ""
    exclusions: List[Exclusion] = field(default_factory=list)
    correction: str = "none"
    ci: float = 0.95
    bootstrap: int = 2000
    coding: CodingPlan = field(default_factory=CodingPlan)
    text: str = ""
    sha256: str = ""
    path: str = ""


_PLAN_SECTIONS = {"study", "conditions", "hypotheses", "analysis", "coding"}


def load_plan(path: PathLike) -> Plan:
    """The plan in the file at ``path``, read and checked (``PlanError`` with every problem
    found)."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise PlanError([f"cannot read it: {error.strerror or error}"], str(path)) from None
    return parse_plan(raw.decode("utf-8", "replace"), str(path), sha=rg.sha256(raw))


def parse_plan(text: str, path: str = "", sha: str = "") -> Plan:
    """Read and check a plan; ``PlanError`` with every problem found."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise PlanError([f"not valid TOML: {error}"], path) from None
    problems: List[str] = []
    for key in sorted(set(data) - _PLAN_SECTIONS):
        problems.append(f"[{key}] is not a plan section (they are {sorted(_PLAN_SECTIONS)})")
    study = _table(data, "study", problems)
    for key in sorted(set(study) - {"id", "title", "authors", "protocols", "summary"}):
        problems.append(f"study.{key} is not a study field (id, title, authors, protocols, summary)")
    ident = study.get("id")
    if not isinstance(ident, str) or not STUDY.match(ident):
        problems.append(f"study.id must be a short lowercase id: letters, digits, - _ . (got {ident!r}); "
                        "sessions name it in meta.prereg")
    title = study.get("title")
    if not isinstance(title, str) or not title.strip():
        problems.append("study.title must say what the study asks")
    authors = study.get("authors", [])
    if not isinstance(authors, list) or not all(isinstance(a, str) and PSEUDONYM.match(a) for a in authors):
        problems.append("study.authors must be pseudonyms (R01, O01 ...): a plan is kept in the record for good "
                        "and is never forgotten, so it names nobody")
        authors = []
    protocols = study.get("protocols")
    if not isinstance(protocols, list) or not protocols or not all(isinstance(p, str) and p for p in protocols):
        problems.append("study.protocols must list the protocols the study runs (name@version, as sessions "
                        "record them: \"mirror-mark@1\")")
        protocols = []

    conditions: Dict[str, Condition] = {}
    raw_conditions = data.get("conditions", {})
    if not isinstance(raw_conditions, dict) or not raw_conditions:
        problems.append("[conditions.<id>] tables are needed: each says where a condition happens")
        raw_conditions = {}
    for cid, table in raw_conditions.items():
        condition = _condition(cid, table, f"conditions.{cid}", problems)
        if condition is not None:
            conditions[cid] = condition

    hypotheses = parse_hypotheses(data.get("hypotheses"), conditions, problems)
    if not hypotheses and not any(p.startswith("hypotheses") for p in problems):
        problems.append("[[hypotheses]] are needed: at least one, each with its primary measure")

    analysis = _table(data, "analysis", problems)
    known = {"description", "membership", "planned_sessions", "stopping", "exclusions", "correction", "ci",
             "bootstrap"}
    for key in sorted(set(analysis) - known):
        problems.append(f"analysis.{key} is not an analysis field ({', '.join(sorted(known))})")
    membership = analysis.get("membership", "protocol")
    if membership not in MEMBERSHIP:
        problems.append(f"analysis.membership must be one of {list(MEMBERSHIP)} (got {membership!r})")
    planned = analysis.get("planned_sessions")
    if not isinstance(planned, int) or isinstance(planned, bool) or planned < 1:
        problems.append("analysis.planned_sessions must be the number of usable sessions the study stops at "
                        "(the stopping rule), a whole number ≥ 1")
        planned = 0
    stopping = analysis.get("stopping")
    if not isinstance(stopping, str) or not stopping.strip():
        problems.append("analysis.stopping must say, in words, when data collection stops and why")
    correction = analysis.get("correction")
    if correction is None:
        if len(hypotheses) > 1:
            problems.append("analysis.correction must say how the p-values of several hypotheses are corrected: "
                            f"one of {list(CORRECTIONS)}")
        correction = "none"
    elif correction not in CORRECTIONS:
        problems.append(f"analysis.correction must be one of {list(CORRECTIONS)} (got {correction!r})")
    ci = analysis.get("ci", 0.95)
    if not isinstance(ci, float) or not 0.5 <= ci < 1:
        problems.append(f"analysis.ci must be the confidence level, between 0.5 and 1 (got {ci!r})")
        ci = 0.95
    draws = analysis.get("bootstrap", 2000)
    if not isinstance(draws, int) or isinstance(draws, bool) or not 200 <= draws <= 100_000:
        problems.append(f"analysis.bootstrap must be the number of bootstrap draws, 200 to 100000 (got {draws!r})")
        draws = 2000
    exclusions = _exclusions(analysis.get("exclusions", []), conditions, problems)

    coding = _coding(data.get("coding"), problems)
    for hypothesis in hypotheses:
        if hypothesis.measure.coding and not coding.schemes:
            problems.append(f"hypotheses {hypothesis.id}: its measure is coded ({hypothesis.measure.coding}); "
                            "list the scheme's file in [coding] schemes, so it is registered with the plan")
    if problems:
        raise PlanError(problems, path)
    return Plan(study=ident, title=title.strip(), protocols=list(protocols), conditions=conditions,
                hypotheses=hypotheses, authors=list(authors), summary=str(study.get("summary", "")).strip(),
                description=str(analysis.get("description", "")).strip(), membership=membership,
                planned_sessions=planned, stopping=stopping.strip(), exclusions=exclusions, correction=correction,
                ci=float(ci), bootstrap=int(draws), coding=coding, text=text,
                sha256=sha or rg.sha256(text), path=path)


def _table(data: Dict[str, Any], key: str, problems: List[str]) -> Dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        problems.append(f"[{key}] must be a table")
        return {}
    if key == "study" and not value:
        problems.append("[study] is needed: id, title, protocols")
    return value


def _condition(cid: str, table: Any, where: str, problems: List[str]) -> Optional[Condition]:
    """One ``[conditions.<id>]`` table checked and read; problems are added to ``problems``,
    and ``None`` is returned only when the table is not a table at all."""
    if not IDENT.match(cid):
        problems.append(f"{where}: a condition's id is a short name: letters, digits, - _ .")
    if not isinstance(table, dict):
        problems.append(f"{where} must be a table (description, session, anchor, start, end, until, max)")
        return None
    for key in sorted(set(table) - {"description", "session", "anchor", "start", "end", "until", "max"}):
        problems.append(f"{where}.{key} is not a condition field (description, session, anchor, start, end, until, max)")
    session = table.get("session", {})
    if not isinstance(session, dict):
        problems.append(f"{where}.session must be a table of session-file paths and values "
                        "({ \"meta.condition\" = \"alone\" })")
        session = {}
    window = rg.Window.parse(table, where, problems)
    if window.anchor is None and not session:
        problems.append(f"{where}: say where it happens: an anchor (a part of each session) or session = {{ ... }} "
                        "(whole sessions)")
    return Condition(cid, str(table.get("description", "")).strip(), dict(session), window)


def _measure(value: Any, where: str, problems: List[str]) -> Optional[Measure]:
    """A hypothesis's measure, written as ``"<kind>.<field>"`` or as a table (rows
    aggregated, or a coded measure: ``coding``, ``code``, ``value``), checked and read;
    ``None`` when it cannot be used, with the reason added to ``problems``."""
    if isinstance(value, str):
        kind, _, path = value.partition(".")
        if not kind or not path:
            problems.append(f"{where}: a measure written as text is <row kind>.<field> (\"state.valence\"); "
                            "otherwise a table")
            return None
        return Measure(kind=kind, field=path)
    if not isinstance(value, dict):
        problems.append(f"{where} must be a table: {{ kind, where, field, aggregate }} or {{ coding, code, value }}")
        return None
    how = value.get("aggregate", "mean")
    if how not in AGGREGATES:
        problems.append(f"{where}.aggregate must be one of {list(AGGREGATES)} (got {how!r})")
        how = "mean"
    if "coding" in value:
        for key in sorted(set(value) - {"coding", "code", "value", "aggregate"}):
            problems.append(f"{where}.{key} is not a field of a coded measure (coding, code, value, aggregate)")
        if not isinstance(value.get("coding"), str) or not isinstance(value.get("code"), str):
            problems.append(f"{where}: a coded measure names its scheme (coding = \"...\") and code (code = \"...\")")
            return None
        target = value.get("value")
        if target is not None and not isinstance(target, str):
            problems.append(f"{where}.value must be one of the code's values, as text")
        return Measure(coding=value["coding"], code=value["code"], value=target, aggregate=how)
    for key in sorted(set(value) - {"kind", "where", "field", "aggregate"}):
        problems.append(f"{where}.{key} is not a measure field (kind, where, field, aggregate)")
    kind = value.get("kind")
    if not isinstance(kind, str) or not kind:
        problems.append(f"{where}.kind must be the kind of row measured (state, measure, scenario, action ...)")
        return None
    conditions = value.get("where", {})
    if not isinstance(conditions, dict):
        problems.append(f"{where}.where must be a table of data paths and values")
        conditions = {}
    rg.Match.parse({"kind": kind, "where": conditions}, where, problems)
    path = value.get("field", "")
    if not isinstance(path, str):
        problems.append(f"{where}.field must be a dotted path into the rows' data")
        path = ""
    if not path and how not in ("count", "any"):
        problems.append(f"{where}: a {how} needs field = \"...\" (only count and any work on rows alone)")
    return Measure(kind=kind, where=dict(conditions), field=path, aggregate=how)


def parse_hypotheses(raw: Any, conditions: Dict[str, Condition], problems: List[str],
                     where: str = "hypotheses") -> List[Hypothesis]:
    """The ``[[hypotheses]]`` tables (``raw``) checked and read against the plan's
    conditions. Every problem is added to ``problems`` and a sensible default stands in so
    the rest can still be checked; a hypothesis without a usable measure is left out.
    ``where`` names the section in the problems (amendments and ``--explore`` files use
    their own)."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        problems.append(f"{where} must be [[{where}]] tables")
        return []
    out: List[Hypothesis] = []
    for index, table in enumerate(raw):
        place = f"{where}[{index}]"
        if not isinstance(table, dict):
            problems.append(f"{place} must be a table")
            continue
        known = {"id", "statement", "measure", "compare", "design", "direction", "alpha", "minimum_effect",
                 "unit", "permutations", "seed"}
        for key in sorted(set(table) - known):
            problems.append(f"{place}.{key} is not a hypothesis field ({', '.join(sorted(known))})")
        hid = table.get("id")
        if not isinstance(hid, str) or not IDENT.match(hid):
            problems.append(f"{place}.id must be a short name (H1, H2 ...)")
            hid = f"#{index + 1}"
        elif any(h.id == hid for h in out):
            problems.append(f"{place}: {hid} is used twice")
        place = f"{where} {hid}"
        statement = table.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            problems.append(f"{place}.statement must say, in words, what is predicted")
            statement = ""
        measure = _measure(table.get("measure"), f"{place}.measure", problems) if "measure" in table else None
        if "measure" not in table:
            problems.append(f"{place}.measure is needed: the primary measure")
        pair = table.get("compare")
        a = b = ""
        if not isinstance(pair, dict) or set(pair) != {"a", "b"}:
            problems.append(f"{place}.compare must be {{ a = \"<condition>\", b = \"<condition>\" }}: b is compared "
                            "with a")
        else:
            a, b = str(pair["a"]), str(pair["b"])
            for name in (a, b):
                if name not in conditions:
                    problems.append(f"{place}.compare: no condition {name!r} (conditions: {sorted(conditions)})")
            if a == b:
                problems.append(f"{place}.compare: a and b are the same condition")
        design = table.get("design", "between")
        if design not in DESIGNS:
            problems.append(f"{place}.design must be one of {list(DESIGNS)} (got {design!r})")
            design = "between"
        direction = table.get("direction")
        if direction not in DIRECTIONS:
            problems.append(f"{place}.direction must be one of {list(DIRECTIONS)}: greater (b > a), less (b < a), "
                            f"two-sided (got {direction!r})")
            direction = "two-sided"
        alpha = table.get("alpha")
        if not isinstance(alpha, float) or not 0 < alpha < 0.5:
            problems.append(f"{place}.alpha must be the significance level, a number between 0 and 0.5 (got {alpha!r})")
            alpha = 0.05
        minimum = table.get("minimum_effect")
        allowed = EFFECTS.get(design, ())
        if not isinstance(minimum, dict) or len(minimum) != 1:
            problems.append(f"{place}.minimum_effect must be the smallest effect of interest, one of "
                            f"{{ {' | '.join(f'{e} = <number>' for e in allowed)} }} for a {design} design")
            minimum = {"difference": 0.0}
        (stat, size), = minimum.items()
        if stat not in allowed:
            problems.append(f"{place}.minimum_effect: {stat} is not an effect size of a {design} design "
                            f"({', '.join(allowed)})")
        if isinstance(size, bool) or not isinstance(size, (int, float)) or size <= 0:
            problems.append(f"{place}.minimum_effect.{stat} must be a positive number")
            size = 0.0
        if stat == "cliffs_delta" and size >= 1:
            problems.append(f"{place}.minimum_effect.cliffs_delta must be below 1")
        unit = table.get("unit", "session")
        if unit not in UNITS:
            problems.append(f"{place}.unit must be one of {list(UNITS)} (got {unit!r})")
            unit = "session"
        if design == "paired" and unit != "session":
            problems.append(f"{place}: a paired design pairs sessions: unit = \"session\"")
        permutations = table.get("permutations", 10_000)
        if not isinstance(permutations, int) or isinstance(permutations, bool) or not 1000 <= permutations <= 1_000_000:
            problems.append(f"{place}.permutations must be 1000 to 1000000 (got {permutations!r})")
            permutations = 10_000
        seed = table.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            problems.append(f"{place}.seed must be a whole number ≥ 0")
            seed = 0
        if measure is None:
            continue
        out.append(Hypothesis(hid, statement.strip(), measure, a, b, design, direction, float(alpha),
                              (stat, float(size)), unit, int(permutations), int(seed)))
    return out


def _exclusions(raw: Any, conditions: Dict[str, Condition], problems: List[str]) -> List[Exclusion]:
    """``analysis.exclusions`` checked and read: each rule known, with a reason, and only
    the options that rule takes."""
    if not isinstance(raw, list):
        problems.append("analysis.exclusions must be a list of { rule = ..., reason = ... }")
        return []
    out = []
    takes = {"ended_early": {"expected"}, "welfare": {"actions"}, "min_duration": {"seconds"},
             "missing_condition": {"conditions"}, "min_rows": {"kind", "n", "where"}}
    for index, entry in enumerate(raw):
        where = f"analysis.exclusions[{index}]"
        if not isinstance(entry, dict) or entry.get("rule") not in RULES:
            problems.append(f"{where}: rule must be one of {sorted(RULES)}")
            continue
        rule = entry["rule"]
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            problems.append(f"{where}: reason must say why such a session is left out")
            reason = RULES[rule]
        options = {k: v for k, v in entry.items() if k not in ("rule", "reason")}
        for key in sorted(set(options) - takes[rule]):
            problems.append(f"{where}.{key}: the {rule} rule takes {sorted(takes[rule]) or 'nothing'}")
        if rule == "min_duration" and not isinstance(options.get("seconds"), (int, float)):
            problems.append(f"{where}: min_duration needs seconds = <number>")
        if rule == "min_rows" and (not isinstance(options.get("kind"), str) or not isinstance(options.get("n"), int)):
            problems.append(f"{where}: min_rows needs kind = \"<row kind>\" and n = <whole number>")
        if rule == "missing_condition":
            for name in options.get("conditions", []):
                if name not in conditions:
                    problems.append(f"{where}: no condition {name!r}")
        out.append(Exclusion(rule, reason.strip(), options))
    return out


def _coding(raw: Any, problems: List[str]) -> CodingPlan:
    """The ``[coding]`` table checked and read; with none, a plan without blind coding."""
    if raw is None:
        return CodingPlan()
    if not isinstance(raw, dict):
        problems.append("[coding] must be a table")
        return CodingPlan()
    for key in sorted(set(raw) - {"schemes", "statistic", "min_reliability", "min_coders"}):
        problems.append(f"coding.{key} is not a coding field (schemes, statistic, min_reliability, min_coders)")
    schemes = raw.get("schemes", [])
    if not isinstance(schemes, list) or not all(isinstance(s, str) for s in schemes):
        problems.append("coding.schemes must list the coding schemes' files, relative to the plan")
        schemes = []
    statistic = raw.get("statistic", "krippendorff")
    if statistic not in ("krippendorff", "cohen", "fleiss"):
        problems.append("coding.statistic must be krippendorff, cohen or fleiss")
    least = raw.get("min_reliability")
    if least is not None and (not isinstance(least, float) or not 0 < least <= 1):
        problems.append("coding.min_reliability must be a number between 0 and 1")
        least = None
    coders = raw.get("min_coders", 2)
    if not isinstance(coders, int) or coders < 1:
        problems.append("coding.min_coders must be a whole number ≥ 1")
        coders = 2
    return CodingPlan(list(schemes), statistic, least, coders)


# ------------------------------------------------------------------ registrations
@dataclass
class Registration:
    """A ``prereg`` row: a plan registered (``action = "register"``) or amended."""

    study: str
    action: str
    sha256: str
    plan_text: str
    seq: int
    t: float
    hash: str
    who: str
    record: str
    data: Dict[str, Any]
    via: str = ""

    @property
    def when(self) -> str:
        """When it was registered, in UTC, for people."""
        return dt.datetime.fromtimestamp(self.t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def intact(self) -> bool:
        """Whether the plan text in the row still has the SHA-256 the row gives."""
        return rg.sha256(self.plan_text) == self.sha256


def registrations(root: PathLike = DEFAULT_ROOT, study: Optional[str] = None) -> List[Registration]:
    """The record's ``prereg`` rows (and notes holding one), in chain order."""
    out = []
    for row in rg.tagged(root, "prereg"):
        data = row.get("data") or {}
        if not isinstance(data.get("study"), str) or (study is not None and data["study"] != study):
            continue
        out.append(Registration(data["study"], str(data.get("action") or "register"), str(data.get("sha256") or ""),
                                str(data.get("plan") or ""), int(row["seq"]), float(row["t"]), str(row.get("hash")),
                                str(row.get("who") or ""), Path(root).name, data, row.get("via", "")))
    return out


def plan_holds_names(plan_text: str, root: PathLike) -> List[str]:
    """Names from the participants registry that the plan's text holds (it must hold none)."""
    return rg.names_in(plan_text, [n for n in read_registry(root) if not n.startswith("[")])


def register(plan_path: PathLike, root: PathLike = DEFAULT_ROOT, who: str = "", amend: Optional[str] = None,
             writer: Optional[rg.RowWriter] = None, protocol_folders: Sequence[PathLike] = (rg.PROTOCOLS,),
             records: Optional[rg.Records] = None, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Register a plan (``amend``: why a registered plan changed). Returns the row's data
    with its seq and hash. Refused (``PlanError``) for a plan that does not parse, names a
    person, is already registered as it is, differs from the registered one without
    ``amend``, or comes after a session already named the study."""
    plan = load_plan(plan_path)
    root = Path(root)
    records = records or rg.Records.find(root, experiments=True)
    problems: List[str] = []
    named = plan_holds_names(plan.text, root)
    if named:
        problems.append(f"the plan names {len(named)} person(s) from the participants registry; a plan is kept in "
                        "the record for good and cannot be forgotten: write pseudonyms (R01), not names")
    registry = read_registry(root)
    if who and who in registry:
        problems.append(f"register as a pseudonym ({registry[who].get('pseudonym')}), not a name")
    elif who and not PSEUDONYM.match(who):
        problems.append(f"--who must be a pseudonym such as R01 (got {who!r})")
    earlier = registrations(root, plan.study)
    if any(r.sha256 == plan.sha256 for r in earlier):
        same = next(r for r in earlier if r.sha256 == plan.sha256)
        problems.append(f"this plan is already registered as it is (seq {same.seq}, {same.when})")
    elif earlier and not amend:
        problems.append(f"{plan.study} is registered with another plan (sha256 {earlier[-1].sha256[:16]}…, "
                        f"{earlier[-1].when}); to change it register an amendment (--amend \"why\"). Once "
                        "sessions have begun, an amendment's analyses are exploratory")
    elif amend is not None and not earlier:
        problems.append(f"{plan.study} is not registered yet: register it first (no --amend)")
    if not earlier:
        begun = [f"{records.label(r)}:{info['id']}" for r in records.roots
                 for chained in [rg.chained_begins(r)] for info in rg.sessions_of(r)
                 if plan.study in ((info.get("meta") or {}).get("prereg"),
                                   (rg.as_chained(info, chained)[0].get("meta") or {}).get("prereg"))]
        if begun:
            problems.append(f"{len(begun)} session(s) already name {plan.study} ({', '.join(begun[:3])}): a plan is "
                            "registered before any session of its study")
    schemes: Dict[str, str] = {}
    base = Path(plan_path).parent
    for ref in plan.coding.schemes:
        path = (base / ref) if not Path(ref).is_absolute() else Path(ref)
        try:
            raw = path.read_bytes()
            sid = str((tomllib.loads(raw.decode("utf-8")).get("scheme") or {}).get("id") or "")
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
            problems.append(f"coding scheme {ref}: cannot read it ({error})")
            continue
        if not sid:
            problems.append(f"coding scheme {ref}: it has no [scheme] id")
            continue
        schemes[sid] = rg.sha256(raw)
    for hypothesis in plan.hypotheses:
        if hypothesis.measure.coding and hypothesis.measure.coding not in schemes and not problems:
            problems.append(f"hypothesis {hypothesis.id} is coded with {hypothesis.measure.coding!r}, which is not "
                            f"among the [coding] schemes ({sorted(schemes)})")
    if problems:
        raise PlanError(problems, str(plan_path))
    protocols = {}
    for ref in plan.protocols:
        info = rg.protocol_info(ref, protocol_folders)
        protocols[ref] = None if info is None else {"ident": info.ident, "sha256": info.sha256,
                                                     "file": Path(info.path).name}
        if info is None:
            log(f"note: no protocol file here is {ref}; its digest is not registered")
    shown_path = str(plan_path) if not Path(plan_path).is_absolute() else Path(plan_path).name
    data = {"action": "amend" if earlier else "register", "study": plan.study, "sha256": plan.sha256,
            "plan": plan.text, "plan_file": shown_path, "protocols": protocols, "schemes": schemes,
            "hypotheses": [h.id for h in plan.hypotheses], "planned_sessions": plan.planned_sessions,
            "membership": plan.membership}
    if earlier:
        data.update(rationale=str(amend), supersedes=earlier[-1].sha256)
    writer = writer or rg.RowWriter(root, log=log)
    row = writer.write("prereg", data, who=who)
    return {**data, "seq": row.get("seq"), "hash": row.get("hash"), "t": row.get("t"), "via": row.get("via", "")}


# ------------------------------------------------------------------ the study's sessions
@dataclass
class SessionStatus:
    """One session considered for a study: where it is, its session file, whether it names
    the study, whether it is included and if not why, notes on it, its condition windows
    (``units``: condition -> ``(start, end, first seq)``) and its rows."""

    record: str
    root: Path
    info: Dict[str, Any]
    named: bool
    included: bool = False
    excluded: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    units: Dict[str, List[Tuple[float, float, Optional[int]]]] = field(default_factory=dict)
    rows: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def id(self) -> str:
        """The session's id."""
        return str(self.info["id"])

    @property
    def key(self) -> str:
        """The session's id, prefixed by its record's label when it is not the life's own
        record."""
        return f"{self.record}:{self.id}" if self.record != "research" else self.id

    @property
    def started(self) -> float:
        """When the session began (seconds since the epoch; 0 if not known)."""
        return float(self.info.get("started") or 0.0)

    @property
    def protocol(self) -> str:
        """The protocol the session ran (``name@version``), or ``""``."""
        return str(self.info.get("protocol") or "")


@dataclass
class Result:
    """One hypothesis tested: confirmatory (as registered) or exploratory."""

    hypothesis: Hypothesis
    label: str
    source: str
    a: List[Tuple[str, float]] = field(default_factory=list)       # (session, value)
    b: List[Tuple[str, float]] = field(default_factory=list)
    pairs: List[Tuple[str, float, float]] = field(default_factory=list)
    n_a: int = 0
    n_b: int = 0
    mean_a: float = float("nan")
    mean_b: float = float("nan")
    difference: float = float("nan")
    difference_ci: Tuple[float, float] = (float("nan"), float("nan"))
    effect_name: str = ""
    effect: float = float("nan")
    effect_ci: Tuple[float, float] = (float("nan"), float("nan"))
    cliffs_delta: Optional[float] = None
    p: float = float("nan")
    p_adjusted: float = float("nan")
    permutations: int = 0
    exact: bool = False
    verdict: str = "not tested"
    minimum: str = ""
    problems: List[str] = field(default_factory=list)
    note: str = ""
    ci_level: float = 0.95

    def as_dict(self) -> Dict[str, Any]:
        """The result as plain JSON-ready values, the hypothesis as the plan writes it."""
        out = {k: v for k, v in self.__dict__.items() if k != "hypothesis"}
        out["hypothesis"] = self.hypothesis.as_dict()
        return _plain(out)

    def describe(self) -> str:
        """The result in one line: the verdict, the difference and the effect size each with
        its confidence interval, the p-value (and corrected p), alpha, and the
        smallest-effect reading."""
        h = self.hypothesis
        if self.verdict == "not tested":
            return f"{h.id} NOT TESTED: {'; '.join(self.problems) or 'no data'}"
        sided = {"greater": "one-sided, b > a", "less": "one-sided, b < a"}.get(h.direction, "two-sided")
        units = f"{len(self.pairs)} sessions" if h.design == "paired" else f"n {self.n_a} and {self.n_b} {h.unit}s"
        adjusted = (f", corrected p = {_p(self.p_adjusted)}" if not math.isnan(self.p_adjusted)
                    and abs(self.p_adjusted - self.p) > 1e-12 else "")
        level = f"{self.ci_level:.0%}"
        return (f"{h.id} {self.verdict.upper()}: {h.b} vs {h.a} ({h.design}, {units}): difference "
                f"{_n(self.difference, True)} [{level} CI {_n(self.difference_ci[0])}, {_n(self.difference_ci[1])}], "
                f"{self.effect_name} {_n(self.effect)} [{_n(self.effect_ci[0])}, {_n(self.effect_ci[1])}]; "
                f"p = {_p(self.p)} ({sided}{', exact' if self.exact else ''}){adjusted}, alpha {h.alpha:g}. "
                f"{self.minimum}")


def _n(value: Optional[float], sign: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:+.3g}" if sign else f"{value:.3g}"


def _p(value: float) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:.2g}" if value < 0.001 else f"{value:.3f}"


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating, np.integer)):
        return _plain(value.item())
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass
class Reliability:
    """Agreement between coders on one code of a scheme: how many segments two or more
    coded, raw agreement, the statistic the plan chose with its bootstrap interval,
    Krippendorff's alpha with its interval (and Cohen's or Fleiss' kappa where they apply),
    and how many disagreements were left unresolved."""

    scheme: str
    code: str
    coders: List[str]
    segments: int
    coded: int                       # segments with at least two coders
    agreement: float
    statistic: str
    value: float
    ci: Tuple[float, float]
    alpha: float
    alpha_ci: Tuple[float, float]
    cohen: Optional[float] = None
    fleiss: Optional[float] = None
    disagreements: int = 0
    unresolved: int = 0


@dataclass
class StudyCheck:
    """Everything ``check_study`` found, for the command line and the study report."""

    plan: Optional[Plan]
    plan_path: str
    registration: Optional[Registration]
    registrations: List[Registration]
    records: rg.Records
    verdicts: Dict[str, Verdict]
    file_sha256: str = ""
    file_matches: Optional[bool] = None
    file_diff: List[str] = field(default_factory=list)
    sessions: List[SessionStatus] = field(default_factory=list)
    confirmatory: List[Result] = field(default_factory=list)
    exploratory: List[Result] = field(default_factory=list)
    reliability: List[Reliability] = field(default_factory=list)
    deviations: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    fatal: str = ""

    @property
    def included(self) -> List[SessionStatus]:
        """The sessions the analysis uses."""
        return [s for s in self.sessions if s.included]

    @property
    def excluded(self) -> List[SessionStatus]:
        """The sessions left out, each with why."""
        return [s for s in self.sessions if not s.included]

    @property
    def amendments(self) -> List[Registration]:
        """Every registration other than the one in effect."""
        reg = self.registration
        return [r for r in self.registrations if reg is None or r.seq != reg.seq]

    def ok(self) -> bool:
        """Whether the study could be checked and nothing deviates from its plan."""
        return not self.fatal and not self.deviations

    def as_dict(self) -> Dict[str, Any]:
        """Everything found, as plain JSON-ready values (``--json``)."""
        reg = self.registration
        return _plain({
            "study": self.plan.study if self.plan else None, "title": self.plan.title if self.plan else None,
            "plan_file": self.plan_path, "file_sha256": self.file_sha256, "file_matches": self.file_matches,
            "registration": None if reg is None else {k: v for k, v in reg.__dict__.items() if k not in ("data",)},
            "amendments": [{k: v for k, v in r.__dict__.items() if k not in ("data", "plan_text")}
                           for r in self.amendments],
            "verdicts": {k: {"ok": v.ok, "rows": v.rows, "head": v.head, "problem": v.problem}
                         for k, v in self.verdicts.items()},
            "sessions": [{"record": s.record, "id": s.id, "protocol": s.protocol, "started": s.started,
                          "named": s.named, "included": s.included, "excluded": s.excluded, "notes": s.notes,
                          "windows": {c: len(u) for c, u in s.units.items()}} for s in self.sessions],
            "confirmatory": [r.as_dict() for r in self.confirmatory],
            "exploratory": [r.as_dict() for r in self.exploratory],
            "reliability": [r.__dict__ for r in self.reliability],
            "deviations": self.deviations, "notes": self.notes, "fatal": self.fatal})


def _begin_seq(status: SessionStatus) -> Optional[int]:
    seq = status.info.get("first_seq")
    return int(seq) if isinstance(seq, int) else None


def _governing(regs: List[Registration], first: Optional[SessionStatus]) -> Optional[Registration]:
    """The registration in effect when the study's first session began: the last one
    before it (by the record's order for the life's own sessions, by time for a fork's)."""
    if not regs:
        return None
    if first is None:
        return regs[-1]
    before = []
    for reg in regs:
        seq = _begin_seq(first)
        if reg.t <= first.started and (first.record != "research" or seq is None or reg.seq < seq):
            before.append(reg)
    return before[-1] if before else regs[0]


def _after(reg: Registration, status: SessionStatus, main_label: str) -> Tuple[bool, str]:
    """Whether a session began after a registration, and how that is known."""
    seq = _begin_seq(status)
    if status.record == main_label and seq is not None:
        if seq < reg.seq:
            return False, (f"it began (seq {seq}) before the plan was registered (seq {reg.seq}) — the record's "
                           f"own order")
    if status.started < reg.t:
        return False, (f"it began {dt.datetime.fromtimestamp(status.started, dt.timezone.utc):%Y-%m-%d %H:%M:%S} "
                       f"UTC, before the plan was registered ({reg.when})")
    return True, ""


def _candidates(plan: Plan, records: rg.Records,
                regs: List[Registration]) -> Tuple[List[SessionStatus], List[str], List[str]]:
    """Sessions that belong to the study, in the order they began; notes on sessions of
    its protocols that do not; and the sessions of the study (by the chain or by their
    file) whose session file differs from their chained ``session.begin`` row in what a
    study reads (``_rigour.as_chained``: the chain's is used, and the difference is a
    deviation)."""
    out, notes, differ = [], [], []
    first_reg = regs[0] if regs else None
    for root in records.roots:
        label = records.label(root)
        begun = rg.chained_begins(root)
        for filed in rg.sessions_of(root):
            info, differs = rg.as_chained(filed, begun)
            named = (info.get("meta") or {}).get("prereg")
            runs = any(rg.protocol_matches(p, info.get("protocol")) for p in plan.protocols)
            if differs and (named == plan.study or (filed.get("meta") or {}).get("prereg") == plan.study or runs):
                differ.append(f"session {label}:{info['id']}: {differs}")
            if named == plan.study:
                out.append(SessionStatus(label, root, info, True))
            elif named and runs:
                notes.append(f"{label}:{info['id']} runs {info.get('protocol')} for another study ({named}); "
                             "not part of this one")
            elif plan.membership == "protocol" and runs:
                if first_reg is not None and float(info.get("started") or 0) >= first_reg.t:
                    out.append(SessionStatus(label, root, info, False))
    out.sort(key=lambda s: (s.started, s.record, s.id))
    return out, notes, differ


def study_sessions(study: str, records: Union[PathLike, rg.Records] = DEFAULT_ROOT) -> List[SessionStatus]:
    """The sessions that belong to a registered study (by its latest registration's
    membership rule), whether or not the analysis will include them: what blind coding
    codes, so coders do not learn which sessions were excluded."""
    records = records if isinstance(records, rg.Records) else rg.Records.find(records, experiments=True)
    regs = registrations(records.main, study)
    if not regs:
        raise KeyError(f"{study} is not registered in {records.main}")
    plan = parse_plan(regs[-1].plan_text, f"registered plan (seq {regs[-1].seq})", regs[-1].sha256)
    return _candidates(plan, records, regs)[0]


def _exclude(plan: Plan, status: SessionStatus, compared: Sequence[str]) -> List[str]:
    """Why ``status`` is excluded by the plan's rules: one reason per rule it meets (none:
    it is included). ``compared`` is the conditions the hypotheses compare, which
    ``missing_condition`` checks when its own list is not given."""
    reasons = []
    info, rows = status.info, status.rows
    for rule in plan.exclusions:
        hit = False
        if rule.rule == "ended_early":
            expected = rule.options.get("expected", "done")
            hit = info.get("ended") is not None and str(info.get("end_reason") or "") != str(expected)
        elif rule.rule == "welfare":
            wanted = rule.options.get("actions")
            hit = any(r.get("kind") == "welfare" and (not wanted or (r.get("data") or {}).get("action") in wanted)
                      for r in rows)
        elif rule.rule == "min_duration":
            ended = info.get("ended")
            hit = ended is None or float(ended) - status.started < float(rule.options["seconds"])
        elif rule.rule == "missing_condition":
            hit = any(not status.units.get(c) for c in (rule.options.get("conditions") or compared))
        elif rule.rule == "min_rows":
            match = rg.Match(rule.options["kind"], dict(rule.options.get("where") or {}))
            hit = sum(1 for r in rows if match(r)) < int(rule.options["n"])
        if hit:
            reasons.append(f"{rule.rule}: {rule.reason}")
    return reasons


# ------------------------------------------------------------------ tests
def _sign_flip(d: np.ndarray, permutations: int, seed: int, direction: str) -> Tuple[float, bool]:
    """A sign-flip permutation test of mean(d): exact (every sign pattern) when there are
    at most ``permutations`` patterns, else ``permutations`` random ones, p = (k+1)/(N+1)."""
    n = len(d)
    observed = float(np.mean(d))

    def extreme(stats: np.ndarray) -> int:
        if direction == "greater":
            return int(np.sum(stats >= observed - 1e-12))
        if direction == "less":
            return int(np.sum(stats <= observed + 1e-12))
        return int(np.sum(np.abs(stats) >= abs(observed) - 1e-12))

    # Every sign pattern when there are few enough (at most 2^16 rows of signs in memory);
    # otherwise random ones, in chunks of 20,000.
    if n <= 16 and 2 ** n <= permutations:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        return extreme(signs @ d / n) / len(signs), True
    rng = np.random.default_rng(seed)
    count, done = 0, 0
    while done < permutations:
        chunk = min(20_000, permutations - done)
        signs = rng.choice((-1.0, 1.0), size=(chunk, n))
        count += extreme(signs @ d / n)
        done += chunk
    return (count + 1) / (permutations + 1), False


def dz(d: np.ndarray) -> float:
    """The standardised mean difference of paired values, small-sample corrected:
    mean(d) / sd(d) × (1 − 3 / (4(n − 1) − 1))."""
    n = len(d)
    if n < 3:
        return float("nan")
    sd = float(np.std(d, ddof=1))
    if sd == 0:
        return float("nan")
    return float(np.mean(d) / sd * (1 - 3 / (4 * (n - 1) - 1)))


def _minimum_check(h: Hypothesis, estimate: float, ci: Tuple[float, float]) -> str:
    """What the confidence interval ``ci`` of the effect says about the smallest effect of
    interest, in words, read in the predicted direction: at least it, short of it, within it
    both ways (equivalence), or undecided."""
    stat, size = h.minimum
    low, high = ci
    if not all(math.isfinite(v) for v in (estimate, low, high)):
        return f"Whether the effect reaches the smallest effect of interest ({stat} {size:g}) cannot be said."
    if h.direction == "greater":
        reaches, short = low >= size, high < size
    elif h.direction == "less":
        reaches, short = high <= -size, low > -size
    else:
        reaches, short = low >= size or high <= -size, -size < low and high < size
    if -size < low and high < size:
        return (f"The whole interval lies within ±{size:g} ({stat}): no effect as large as the smallest of interest "
                f"(equivalence).")
    if reaches:
        return f"The whole interval is beyond {size:g} ({stat}): the effect is at least the smallest of interest."
    if short:
        return f"The whole interval is short of {size:g} ({stat}): smaller than the smallest effect of interest."
    return f"The interval includes {size:g} ({stat}): whether it reaches the smallest effect of interest is open."


def _bootstrap_two(a: np.ndarray, b: np.ndarray, stat: Callable[[np.ndarray, np.ndarray], float], draws: int,
                   seed: int, level: float) -> Tuple[float, float]:
    """Percentile bootstrap interval at ``level`` of ``stat(a, b)``, resampling each group
    independently ``draws`` times. ``(nan, nan)`` with fewer than two values in a group, or
    when fewer than half the resamples give a finite value."""
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        value = stat(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))])
        if math.isfinite(value):
            values.append(value)
    if len(values) < draws / 2:
        return float("nan"), float("nan")
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def run_hypothesis(h: Hypothesis, statuses: Sequence[SessionStatus], plan: Plan, label: str, source: str,
                   coded: Optional[Callable[[SessionStatus, float, float, Hypothesis], Optional[float]]] = None) -> Result:
    """Test one hypothesis on the included sessions, exactly as written."""
    result = Result(h, label, source, permutations=h.permutations, ci_level=plan.ci)
    per: Dict[str, Dict[str, List[float]]] = {}
    for status in statuses:
        for cond in (h.a, h.b):
            for t0, t1, _ in status.units.get(cond, []):
                if h.measure.coding:
                    value = coded(status, t0, t1, h) if coded else None
                else:
                    value = h.measure.of_rows(rg.within(status.rows, t0, t1))
                if value is not None:
                    per.setdefault(status.key, {}).setdefault(cond, []).append(value)
    if h.design == "paired":
        result.pairs = [(key, float(np.mean(v[h.a])), float(np.mean(v[h.b]))) for key, v in per.items()
                        if v.get(h.a) and v.get(h.b)]
        result.a = [(k, va) for k, va, _ in result.pairs]
        result.b = [(k, vb) for k, _, vb in result.pairs]
    elif h.unit == "session":
        result.a = [(key, float(np.mean(v[h.a]))) for key, v in per.items() if v.get(h.a)]
        result.b = [(key, float(np.mean(v[h.b]))) for key, v in per.items() if v.get(h.b)]
    else:
        result.a = [(key, x) for key, v in per.items() for x in v.get(h.a, [])]
        result.b = [(key, x) for key, v in per.items() for x in v.get(h.b, [])]
    a = np.asarray([v for _, v in result.a], dtype=float)
    b = np.asarray([v for _, v in result.b], dtype=float)
    result.n_a, result.n_b = len(a), len(b)
    result.mean_a = float(np.mean(a)) if len(a) else float("nan")
    result.mean_b = float(np.mean(b)) if len(b) else float("nan")
    seed = h.seed
    if h.design == "paired":
        d = b - a
        if len(d) < 3:
            result.problems.append(f"{len(d)} session(s) have both {h.a} and {h.b}: a paired test needs at least 3")
            return result
        result.difference = float(np.mean(d))
        result.effect_name, result.effect = "dz", dz(d)
        result.p, result.exact = _sign_flip(d, h.permutations, seed, h.direction)
        diff_ci = rg.bootstrap(lambda idx: float(np.mean(d[idx])), len(d), plan.bootstrap, seed + 1, plan.ci)
        eff_ci = rg.bootstrap(lambda idx: dz(d[idx]), len(d), plan.bootstrap, seed + 2, plan.ci)
        result.difference_ci, result.effect_ci = diff_ci[:2], eff_ci[:2]
        if any(key for key, v in per.items() if bool(v.get(h.a)) != bool(v.get(h.b))):
            result.note = "Sessions with only one of the two conditions are not in a paired comparison."
    else:
        if len(a) < 2 or len(b) < 2:
            result.problems.append(f"{len(a)} value(s) for {h.a} and {len(b)} for {h.b}: each group needs at least 2")
            return result
        comparison = compare(a, b, permutations=h.permutations, seed=seed, label_a=h.a, label_b=h.b,
                             unit=h.unit, alternative=h.direction)
        result.difference, result.p = comparison.difference, comparison.p
        result.cliffs_delta = comparison.cliffs_delta
        stat = h.minimum[0] if h.minimum[0] in ("hedges_g", "cliffs_delta") else "hedges_g"
        result.effect_name = stat
        result.effect = comparison.hedges_g if stat == "hedges_g" else comparison.cliffs_delta
        result.difference_ci = _bootstrap_two(a, b, lambda x, y: float(np.mean(y) - np.mean(x)), plan.bootstrap,
                                              seed + 1, plan.ci)
        effect_of = hedges_g if stat == "hedges_g" else cliffs_delta
        result.effect_ci = _bootstrap_two(a, b, effect_of, plan.bootstrap, seed + 2, plan.ci)
        shared = {k for k, _ in result.a} & {k for k, _ in result.b}
        if shared and h.unit == "session":
            result.note = (f"{len(shared)} session(s) gave a value to both groups: the groups are not independent "
                           "(a paired design would pair them).")
        elif h.unit == "window":
            result.note = "Windows from one session are not independent; the p-value treats them as exchangeable."
    stat, size = h.minimum
    estimate, ci = ((result.difference, result.difference_ci) if stat == "difference"
                    else (result.effect, result.effect_ci))
    result.minimum = _minimum_check(h, estimate, ci)
    result.p_adjusted = result.p
    return result


def _decide(results: List[Result], correction: str) -> None:
    """Correct the p-values of the hypotheses together (untested ones count, as p = 1)
    and give each its verdict."""
    m = len(results)
    ps = [r.p if math.isfinite(r.p) else 1.0 for r in results]
    if correction == "bonferroni":
        adjusted = [min(1.0, p * m) for p in ps]
    elif correction == "holm":
        order = sorted(range(m), key=lambda i: ps[i])
        adjusted, running = [1.0] * m, 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * ps[i]))
            adjusted[i] = running
    else:
        adjusted = ps
    for result, p in zip(results, adjusted):
        h = result.hypothesis
        if not math.isfinite(result.p):
            result.verdict = "not tested"
            continue
        result.p_adjusted = p
        direction_ok = (h.direction == "two-sided" or (h.direction == "greater" and result.difference > 0)
                        or (h.direction == "less" and result.difference < 0))
        result.verdict = "supported" if p <= h.alpha and direction_ok else "not supported"


# ------------------------------------------------------------------ checking a study
def check_study(plan_or_study: Union[PathLike, str], records: Union[None, PathLike, rg.Records] = None,
                explore: Sequence[PathLike] = (), allow_broken: bool = False) -> StudyCheck:
    """Check a preregistered study and run its analysis as registered (module docstring)."""
    from .analysis import check as verify_live

    records = records if isinstance(records, rg.Records) else rg.Records.find(records or DEFAULT_ROOT)
    path = Path(str(plan_or_study))
    file_plan, file_sha, file_text = None, "", ""
    if path.is_file():
        raw = path.read_bytes()
        file_sha, file_text = rg.sha256(raw), raw.decode("utf-8", "replace")
        try:
            file_plan = parse_plan(file_text, str(path), file_sha)
            study = file_plan.study
        except PlanError:
            match = re.search(r'(?m)^\s*id\s*=\s*"([^"]+)"', file_text)
            study = match.group(1) if match else ""
    else:
        study = str(plan_or_study)
    verdicts = {records.label(root): verify_live(root) for root in records.roots}
    shown = ""
    if path.is_file():                       # a path as the reader would type it, never this machine's folders
        try:
            shown = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            shown = path.name
    out = StudyCheck(None, shown, None, [], records, verdicts, file_sha)
    for label, verdict in verdicts.items():
        if not verdict.ok:
            out.deviations.append(f"the record {label} does not verify: {verdict.describe()}"
                                  + ("" if allow_broken else " — its sessions are left out"))
    regs = registrations(records.main, study) if study else []
    out.registrations = regs
    if not regs:
        out.fatal = (f"no registration of {study!r} in {records.label(records.main)}: register the plan "
                     f"(python -m brain.research.prereg register PLAN) before the study's first session")
        out.plan = file_plan
        return out
    # The plan in effect: the one registered before the first session of the study.
    probe = parse_plan(regs[0].plan_text, "", regs[0].sha256) if regs[0].intact() else file_plan
    candidates, notes, differ = _candidates(probe, records, regs) if probe else ([], [], [])
    out.notes += notes
    reg = _governing(regs, candidates[0] if candidates else None)
    out.registration = reg
    if not reg.intact():
        out.deviations.append(f"the registration at seq {reg.seq} holds a plan whose SHA-256 is not the one it states: "
                              "the registered text cannot be trusted")
    try:
        plan = parse_plan(reg.plan_text, f"registered plan (seq {reg.seq})", reg.sha256)
    except PlanError as error:
        out.fatal = f"the registered plan does not parse here: {error}"
        out.plan = file_plan
        return out
    out.plan = plan
    if reg.seq != regs[0].seq or probe is None:
        candidates, notes, differ = _candidates(plan, records, regs)
        out.notes = notes
    out.deviations += differ
    if file_sha:
        out.file_matches = file_sha == reg.sha256
        if not out.file_matches:
            out.deviations.append(f"the plan file {shown} has changed since it was registered (sha256 "
                                  f"{reg.sha256[:16]}… registered, {file_sha[:16]}… now): the analysis below is "
                                  "the registered plan's, read from the record")
            out.file_diff = list(difflib.unified_diff(reg.plan_text.splitlines(), file_text.splitlines(),
                                                      "registered", "file now", lineterm="", n=1))[:80]
    for later in regs:
        if later.seq == reg.seq or later.seq < reg.seq:
            continue
        out.deviations.append(f"the plan was amended at seq {later.seq} ({later.when}) after the study's sessions "
                              f"began: \"{later.data.get('rationale', '')}\"; the amended analyses are exploratory")
    # Sessions: registered first, the right protocol, verified, ended, the exclusion rules, the stopping rule.
    compared = sorted({c for h in plan.hypotheses for c in (h.a, h.b)})
    registered_protocols = reg.data.get("protocols") or {}
    valid: List[SessionStatus] = []
    for status in candidates:
        after, why = _after(reg, status, records.label(records.main))
        if not after:
            status.excluded.append(f"before registration: {why}")
            out.deviations.append(f"session {status.key} names the study but {why}")
        if not any(rg.protocol_matches(p, status.protocol) for p in plan.protocols):
            status.excluded.append(f"protocol: it ran {status.protocol or 'no protocol'}, not one the plan names "
                                   f"({', '.join(plan.protocols)})")
            out.deviations.append(f"session {status.key} names the study but ran {status.protocol or 'no protocol'}")
        digest = (status.info.get("meta") or {}).get("digest")
        for ref, known in registered_protocols.items():
            if known and rg.protocol_matches(ref, status.protocol) and digest and digest != known.get("sha256"):
                status.notes.append(f"its protocol file (sha256 {str(digest)[:12]}…) is not the one registered "
                                    f"({known['sha256'][:12]}…)")
                out.deviations.append(f"session {status.key} ran a protocol file that differs from the registered "
                                      f"{known['ident']} (same version, other contents)")
        if not verdicts[status.record].ok and not allow_broken:
            status.excluded.append("its record does not verify")
        if status.info.get("ended") is None:
            status.excluded.append("still open: not ended")
        if status.excluded:
            continue
        status.rows = rg.session_rows(status.root, status.info)
        for cid, condition in plan.conditions.items():
            status.units[cid] = (condition.window.spans(status.rows, status.info)
                                 if condition.selects(status.info) else [])
        reasons = _exclude(plan, status, compared)
        if reasons:
            status.excluded += reasons
            continue
        valid.append(status)
    for index, status in enumerate(valid):
        if index < plan.planned_sessions:
            status.included = True
        else:
            status.excluded.append(f"stopping rule: beyond the {plan.planned_sessions} planned sessions")
    extra = len(valid) - plan.planned_sessions
    if extra > 0:
        out.deviations.append(f"{extra} usable session(s) beyond the {plan.planned_sessions} planned were run; the "
                              "first planned ones are analysed and the rest left out")
    elif extra < 0:
        out.deviations.append(f"only {len(valid)} of the {plan.planned_sessions} planned usable sessions so far: the "
                              "stopping rule is not reached, so these results are interim")
    out.sessions = candidates
    included = out.included

    coded = None
    if plan.coding.schemes or any(h.measure.coding for h in plan.hypotheses):
        coded, reliability, coding_deviations = _coding_for(plan, reg, records, included)
        out.reliability, out.deviations = reliability, out.deviations + coding_deviations
    out.confirmatory = [run_hypothesis(h, included, plan, CONFIRMATORY, f"registered plan (seq {reg.seq})", coded)
                        for h in plan.hypotheses]
    _decide(out.confirmatory, plan.correction)
    left_out = getattr(coded, "unresolved", None)
    if left_out:
        out.deviations.append(f"{len(left_out)} coded segment(s) in the study's windows have no agreed value "
                              "(not coded yet, or coders disagree and it is not resolved): left out of the coded "
                              "measures")
    for result in out.confirmatory:
        if result.verdict == "not tested":
            out.deviations.append(f"hypothesis {result.hypothesis.id} could not be tested: "
                                  + "; ".join(result.problems or ["no data"]))
    # Exploratory: what amendments changed or added, and anything asked with --explore.
    registered = {h.id: h.as_dict() for h in plan.hypotheses}
    for later in regs:
        if later.seq <= reg.seq:
            continue
        try:
            amended = parse_plan(later.plan_text, f"amendment (seq {later.seq})", later.sha256)
        except PlanError as error:
            out.notes.append(f"the amendment at seq {later.seq} does not parse: {error}")
            continue
        for h in amended.hypotheses:
            if registered.get(h.id) != h.as_dict():
                out.exploratory.append(_explore_one(h, amended, included, f"amendment (seq {later.seq})", coded))
    for extra_file in explore:
        out.exploratory += explore_file(extra_file, plan, included, coded)
    return out


def _explore_one(h: Hypothesis, plan: Plan, included: Sequence[SessionStatus], source: str, coded) -> Result:
    for status in included:                     # windows of conditions only an exploration names
        for cid in (h.a, h.b):
            if cid not in status.units:
                condition = plan.conditions[cid]
                status.units[cid] = (condition.window.spans(status.rows, status.info)
                                     if condition.selects(status.info) else [])
    result = run_hypothesis(h, included, plan, EXPLORATORY, source, coded)
    _decide([result], "none")
    return result


def explore_file(path: PathLike, plan: Plan, included: Sequence[SessionStatus], coded=None) -> List[Result]:
    """Hypotheses in a file (``[[hypotheses]]``, and ``[conditions.*]`` beside the
    plan's), run on the study's included sessions and labelled exploratory."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    problems: List[str] = []
    conditions = dict(plan.conditions)
    for cid, table in (data.get("conditions") or {}).items():
        condition = _condition(cid, table, f"conditions.{cid}", problems)
        if condition is not None:
            conditions[cid] = condition
    hypotheses = parse_hypotheses(data.get("hypotheses"), conditions, problems)
    if problems:
        raise PlanError(problems, str(path))
    extended = Plan(**{**plan.__dict__, "conditions": conditions})
    return [_explore_one(h, extended, included, f"--explore {Path(path).name}", coded) for h in hypotheses]


def explore(check: StudyCheck, hypothesis: Dict[str, Any], conditions: Optional[Dict[str, Any]] = None) -> Result:
    """Ask the study's data something the plan did not: one hypothesis table as in a plan
    (and conditions beside the plan's). The result is labelled exploratory and added to
    ``check.exploratory``."""
    problems: List[str] = []
    table = dict(check.plan.conditions)
    for cid, spec in (conditions or {}).items():
        condition = _condition(cid, spec, f"conditions.{cid}", problems)
        if condition is not None:
            table[cid] = condition
    found = parse_hypotheses([hypothesis], table, problems)
    if problems or not found:
        raise PlanError(problems or ["no hypothesis"])
    plan = Plan(**{**check.plan.__dict__, "conditions": table})
    coded = None
    if found[0].measure.coding:
        coded, _, _ = _coding_for(plan, check.registration, check.records, check.included)
    result = _explore_one(found[0], plan, check.included, "explore()", coded)
    check.exploratory.append(result)
    return result


def _coding_for(plan: Plan, reg: Registration, records: rg.Records, included: Sequence[SessionStatus]):
    """The coders' agreed values for coded measures, the reliability of each scheme's
    codes over the study's segments, and the coding's deviations from the plan."""
    from . import coding as cd

    index = cd.CodingIndex(records.main)
    registered = reg.data.get("schemes") or {}
    deviations: List[str] = []
    reliability: List[Reliability] = []
    keys = {(s.record, s.id) for s in included}
    for sid, sha in registered.items():
        state = index.schemes.get(sid)
        if state is None:
            deviations.append(f"coding scheme {sid} was registered but no segment of it has been prepared")
            continue
        if sha not in state.shas:
            deviations.append(f"coding scheme {sid} was prepared from a file (sha256 "
                              f"{', '.join(s[:12] + '…' for s in sorted(state.shas))}) that is not the one registered "
                              f"({sha[:12]}…)")
        segments = [s for s in state.segments.values() if (s.record, s.session) in keys]
        for code in state.scheme.codes if state.scheme else []:
            stats = cd.reliability(state, code.id, segments=[s.id for s in segments],
                                   seed=0, draws=plan.bootstrap, level=plan.ci)
            chosen = {"krippendorff": stats.alpha, "cohen": stats.cohen, "fleiss": stats.fleiss}[plan.coding.statistic]
            chosen_ci = {"krippendorff": stats.alpha_ci, "cohen": stats.cohen_ci,
                         "fleiss": stats.fleiss_ci}[plan.coding.statistic]
            item = Reliability(sid, code.id, stats.coders, stats.segments, stats.paired, stats.agreement,
                               plan.coding.statistic, chosen if chosen is not None else float("nan"), chosen_ci,
                               stats.alpha, stats.alpha_ci, stats.cohen, stats.fleiss, len(stats.disagreements),
                               sum(1 for d in stats.disagreements if d.resolved is None))
            reliability.append(item)
            least = plan.coding.min_reliability
            if least is not None and (not math.isfinite(item.value) or item.value < least):
                deviations.append(f"coding {sid}.{code.id}: {plan.coding.statistic} {_n(item.value)} is below the "
                                  f"planned minimum {least:g}")
            short = sum(1 for s in segments if len(state.coders_of(s.id)) < plan.coding.min_coders)
            if short:
                deviations.append(f"coding {sid}.{code.id}: {short} of {len(segments)} segment(s) were coded by fewer "
                                  f"than {plan.coding.min_coders} coders")
    used = {h.measure.coding for h in plan.hypotheses if h.measure.coding}
    unresolved: set = set()

    def coded(status: SessionStatus, t0: float, t1: float, h: Hypothesis) -> Optional[float]:
        state = index.schemes.get(h.measure.coding)
        if state is None or state.scheme is None:
            return None
        code = state.scheme.code(h.measure.code)
        if code is None:
            return None
        values = []
        for segment in state.segments.values():
            if segment.record != status.record or segment.session != status.id:
                continue
            middle = (segment.start + segment.end) / 2
            if not t0 - 1e-9 <= middle <= t1 + 1e-9:
                continue
            agreed = state.consensus(segment.id, code.id)
            if agreed is None:
                unresolved.add(segment.id)
                continue
            target = h.measure.value if h.measure.value is not None else code.values[-1]
            values.append(float(agreed == target) if not code.numeric else float(agreed))
        return aggregate(values, h.measure.aggregate)

    coded.unresolved = unresolved                                    # type: ignore[attr-defined]
    for sid in used:
        if sid not in index.schemes and sid not in registered:
            deviations.append(f"coding scheme {sid}: no segments prepared, so its coded measures have no values")
    return coded, reliability, deviations


# ------------------------------------------------------------------ the command
def describe(check: StudyCheck) -> List[str]:
    """The study check (``check_study``) as lines for a person, as ``check`` prints it."""
    lines = []
    plan, reg = check.plan, check.registration
    if plan is not None:
        lines.append(f"Study {plan.study}: {plan.title}")
    if check.fatal:
        lines.append(f"CANNOT CHECK: {check.fatal}")
        return lines
    lines.append(f"Registered {reg.when} by {reg.who or 'nobody named'} ({reg.record}, seq {reg.seq}, row "
                 f"{reg.hash[:16]}…): plan sha256 {reg.sha256}")
    if check.file_matches is True:
        lines.append(f"The plan file {check.plan_path} is unchanged since registration.")
    elif check.file_matches is False:
        lines.append(f"The plan file {check.plan_path} HAS CHANGED since registration; the registered plan is used.")
    for label, verdict in check.verdicts.items():
        lines.append(f"Record {label}: {verdict.describe()}")
    lines.append(f"Sessions: {len(check.included)} included, {len(check.excluded)} excluded "
                 f"(planned {plan.planned_sessions}).")
    for status in check.excluded:
        lines.append(f"  - {status.key}: " + "; ".join(status.excluded))
    lines.append(f"Confirmatory ({'p-values corrected: ' + plan.correction if plan.correction != 'none' else 'no correction'}):")
    lines += ["  " + r.describe() for r in check.confirmatory]
    if check.reliability:
        lines.append("Coding reliability:")
        for item in check.reliability:
            lines.append(f"  {item.scheme}.{item.code}: {item.statistic} {_n(item.value)} [{_n(item.ci[0])}, "
                         f"{_n(item.ci[1])}], agreement {_n(item.agreement)}, {item.coded} segments coded by 2+ of "
                         f"{len(item.coders)} coders; {item.unresolved} disagreement(s) unresolved")
    if check.exploratory:
        lines.append("Exploratory (NOT preregistered; for new hypotheses, not for conclusions):")
        lines += ["  " + r.describe() + f" [{r.source}]" for r in check.exploratory]
    lines.append(f"Deviations ({len(check.deviations)}):" if check.deviations else "Deviations: none.")
    lines += [f"  - {d}" for d in check.deviations]
    if check.notes:
        lines.append("Notes:")
        lines += [f"  - {n}" for n in check.notes]
    return lines


def _records(args) -> rg.Records:
    return rg.Records.find(args.root, experiments=args.experiments if args.experiments else True,
                           extra=args.record or ())


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring): validate, register, show or check."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.prereg",
                                     description="Preregistration: register a study's plan, show it, check the study.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, plan=True):
        if plan:
            p.add_argument("plan", help="the plan file (TOML); for show and check also a study id")
        p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the life's record (default research/)")

    validate = sub.add_parser("validate", help="check a plan file and say what it registers")
    validate.add_argument("plan")
    reg = sub.add_parser("register", help="seal a plan into the record, before the study's first session")
    common(reg)
    reg.add_argument("--who", default="", help="your pseudonym (R01)")
    reg.add_argument("--amend", default=None, help="why a registered plan changed (registers an amendment)")
    reg.add_argument("--life", default=None, help="the life's research API, if it is writing the record "
                                                  f"(default {rg.LIFE})")
    reg.add_argument("--token-file", type=Path, default=None, help="the research token (default <root>/.token)")
    show = sub.add_parser("show", help="the registrations of a study and the plan in effect")
    common(show)
    chk = sub.add_parser("check", help="check the study against its registration and run the registered analysis")
    common(chk)
    chk.add_argument("--experiments", type=Path, default=None,
                     help="the forks' folder (default: the forks' records in <root>/experiments/, where "
                          "the record's writer keeps them, and in experiments/ beside the record)")
    chk.add_argument("--record", type=Path, action="append", help="another record to include (repeatable)")
    chk.add_argument("--explore", type=Path, action="append", default=[],
                     help="a file of further hypotheses, run as exploratory (repeatable)")
    chk.add_argument("--allow-broken", action="store_true", help="analyse sessions of a record that does not verify")
    chk.add_argument("--json", action="store_true", help="print the whole result as JSON")
    args = parser.parse_args(argv)

    if args.command == "validate":
        try:
            plan = load_plan(args.plan)
        except PlanError as error:
            print(error, file=sys.stderr)
            return 1
        print(f"{plan.study}: {plan.title}\nsha256 {plan.sha256}\n{len(plan.hypotheses)} hypotheses, "
              f"{len(plan.conditions)} conditions, {plan.planned_sessions} planned sessions, protocols "
              f"{', '.join(plan.protocols)}")
        for h in plan.hypotheses:
            print(f"  {h.id}: {h.prediction()} ({h.design}, {h.direction}, alpha {h.alpha:g}, smallest effect "
                  f"{h.minimum[0]} {h.minimum[1]:g}) on {h.measure.describe()}")
        return 0
    if args.command == "register":
        token = args.token_file.read_text().strip() if args.token_file else None
        try:
            done = register(args.plan, args.root, who=args.who, amend=args.amend,
                            writer=rg.RowWriter(args.root, life=args.life, token=token, log=print))
        except (PlanError, rg.WriteRefused) as error:
            print(error, file=sys.stderr)
            return 1
        print(f"registered {done['study']} ({done['action']}): sha256 {done['sha256']}"
              + (f", seq {done['seq']}, row {str(done['hash'])[:16]}…" if done.get("seq") is not None else "")
              + (" (as a note: the life's API does not take prereg rows yet)" if done.get("via") == "note" else ""))
        return 0
    if args.command == "show":
        study = args.plan
        if Path(study).is_file():
            study = load_plan(study).study
        regs = registrations(args.root, study)
        if not regs:
            print(f"{study} is not registered in {args.root}", file=sys.stderr)
            return 1
        for r in regs:
            print(f"{r.action} seq {r.seq} {r.when} by {r.who or '-'}: sha256 {r.sha256}"
                  + ("" if r.intact() else " (TEXT DOES NOT MATCH ITS SHA-256)")
                  + (f" — {r.data.get('rationale')}" if r.action == "amend" else ""))
        print("\n" + regs[-1].plan_text)
        return 0
    check = check_study(args.plan, _records(args), explore=args.explore, allow_broken=args.allow_broken)
    if args.json:
        print(json.dumps(check.as_dict(), indent=1, ensure_ascii=False))
    else:
        print("\n".join(describe(check)))
    return 0 if check.ok() else 1


if __name__ == "__main__":
    sys.exit(main())
