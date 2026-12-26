"""Exports of the research record: CSV always, Parquet when pyarrow is installed, a data
dictionary, a manifest, and names replaced by pseudonyms by default.

    python -m brain.research.export OUT_DIR --root research [--session ID] [--identified]

**Pseudonymised is the default for anything leaving the Spark.** Every name in the
participants registry (``research/participants.json``) becomes its pseudonym, in every
cell (a ``who``, a ``speaker``, a ``to``, an action's ``target``) and inside free text,
where a name is replaced wherever it stands as a word, in any letter case ("hello anna"
-> "hello R01"). A person the data names but the registry does not (a visitor nobody
registered) gets ``U01``, ``U02`` ... in order of first appearance, numbered afresh for
each export, and the manifest says how many there were. Film characters are not people
and keep their names. Forgotten fields stay ``[forgotten]``. Replacing a name that is
also a word ("Will") replaces the word too: more is replaced than strictly needed,
never less. A registry entry may list ``aliases`` (nicknames), replaced the same way.

``--identified`` keeps the names, for analysis on the Spark itself.

The **manifest** (``manifest.json``) says what the export is: the chain's verdict and
head hash, the code commits and checkpoint fingerprints that produced the rows, the
time range, the filters, each table's rows and columns, and each file's SHA-256.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import io
import json
import re
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from world.api import HEARD_SOURCES

from .analysis import TABLES, ResearchData, _a_person, _iso, load
from .record import DEFAULT_ROOT, FORGOTTEN, provenance

# ------------------------------------------------------------------ pseudonyms


class Pseudonymiser:
    """Names to pseudonyms, in whole values and inside text. A name is found in any letter
    case: as written, and as its letters fold (``Weiß`` as ``WEISS`` too)."""

    def __init__(self, registry: Dict[str, Dict[str, Any]], seen: Iterable[str] = ()):
        self.mapping: Dict[str, str] = {}
        #: Each name as written, by the pseudonym it becomes: what the pattern looks for,
        #: beside its folded form (a name whose letters fold to others is not found as
        #: written by its folded form alone).
        self._written: Dict[str, str] = {}
        for name, entry in registry.items():
            pseudonym = str(entry.get("pseudonym") or "")
            if not pseudonym:
                continue
            for alias in [name] + [str(a) for a in entry.get("aliases") or []]:
                if alias.strip():
                    self.mapping[alias.strip().casefold()] = pseudonym
                    self._written.setdefault(alias.strip(), pseudonym)
        self.unregistered: List[str] = []
        for name in seen:
            if _a_person(name) and name.strip().casefold() not in self.mapping:
                pseudonym = f"U{len(self.unregistered) + 1:02d}"
                self.mapping[name.strip().casefold()] = pseudonym
                self._written.setdefault(name.strip(), pseudonym)
                self.unregistered.append(name)
        names = sorted(set(self.mapping) | set(self._written), key=len, reverse=True)
        self._pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in names) + r")(?!\w)",
                                   re.IGNORECASE) if names else None

    def _pseudonym(self, found: str) -> str:
        """The pseudonym of a name the pattern found, in whatever letters it was written: by
        its folded form, else by the name it matches when case is ignored (``KİM`` is found
        for ``Kim`` but does not fold to ``kim``)."""
        known = self.mapping.get(found.casefold())
        if known is not None:
            return known
        for name, pseudonym in list(self._written.items()) + list(self.mapping.items()):
            if re.fullmatch(re.escape(name), found, re.IGNORECASE):
                return pseudonym
        return FORGOTTEN                    # never reached: the pattern is made of these names

    def text(self, value: Any) -> Any:
        """``value`` with every known name in it replaced by its pseudonym (anything that is
        not text as it is)."""
        if not isinstance(value, str) or self._pattern is None or value == FORGOTTEN:
            return value
        return self._pattern.sub(lambda m: self._pseudonym(m.group(1)), value)

    def frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """A table with every text cell, and every column name, pseudonymised."""
        frame = frame.copy()
        for column in frame.columns:
            series = frame[column]
            if series.dtype == object or pd.api.types.is_string_dtype(series):
                frame[column] = series.map(self.text)
        frame.columns = [self.text(str(c)) for c in frame.columns]
        return frame

    def value(self, value: Any) -> Any:
        """Recursively, for JSON-like values (the manifest, session meta)."""
        if isinstance(value, dict):
            return {self.text(str(k)): self.value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.value(v) for v in value]
        return self.text(value)


#: The prefix of a ``states`` column that holds its bond with one person
#: (``bonds.<name>``: ``analysis._states`` flattens a state row's ``bonds``, keyed by name).
_BONDS = "bonds."


def people_seen(data: ResearchData) -> List[str]:
    """The people the data names, in order of first appearance (for ``U`` numbers):
    speakers (not films), whom it spoke to, who acted, session participants, and whom its
    bonds name (a state row's ``bonds`` are keyed by name, ``record.MAY_NAME``), so that a
    visitor known in the exported window only by its bond with them is pseudonymised too."""
    order: Dict[str, float] = {}

    def add(names: Iterable[Any], times: Iterable[Any]) -> None:
        for name, t in zip(names, times):
            if _a_person(name):
                order[name] = min(order.get(name, float("inf")), float(t) if t == t else float("inf"))

    states = data.states
    if not states.empty:
        for column in states.columns:
            present = states[column].notna()
            if str(column).startswith(_BONDS) and present.any():
                add([str(column)[len(_BONDS):]], [states.loc[present, "t"].min()])
    events = data.events
    if not events.empty and "data.bonds" in events:
        for text, t in zip(events["data.bonds"], events["t"]):
            try:
                bonds = json.loads(text) if isinstance(text, str) else None
            except ValueError:                       # a forgotten field: "[forgotten]"
                continue
            if isinstance(bonds, dict):
                add(list(bonds), [t] * len(bonds))

    utter = data.utterances
    if not utter.empty:
        heard = utter[(utter["kind"] == "heard") & ~utter["media"]]
        add(heard["speaker"], heard["t"])
        said = utter[utter["kind"] == "said"]
        add(said["to"], said["t"])
    events = data.events
    if not events.empty:
        acted = events[events["who"].fillna("").astype(str) != ""]
        add(acted["who"], acted["t"])
    sessions = data.sessions
    if not sessions.empty:
        for names, t in zip(sessions["participant_names"], sessions["started"]):
            add(str(names or "").split(";"), [t] * len(str(names or "").split(";")))
    return sorted(order, key=lambda name: (order[name], name))


def pseudonymise(data: ResearchData) -> ResearchData:
    """The same data with every person's name replaced by a pseudonym (above)."""
    if data.pseudonymised:
        return data
    names = Pseudonymiser(data.registry, people_seen(data))
    tables = {name: names.frame(getattr(data, name)) for name in TABLES}
    # What a pseudonymised report says of each person (report._consent): their role, whether
    # they withdrew, and which version of the consent text they agreed to; not when they
    # agreed, nor what they agreed may be recorded.
    registry = {names.text(name): {"pseudonym": entry.get("pseudonym"), "role": entry.get("role"),
                                   "withdrawn": entry.get("withdrawn"),
                                   "consent": ({"text_version": (entry.get("consent") or {}).get("text_version")}
                                               if entry.get("consent") else None)}
                for name, entry in data.registry.items()}
    return replace(data, registry=registry, pseudonymised=True, unregistered=len(names.unregistered), **tables)


# ------------------------------------------------------------------ the data dictionary
_KNOWN: Dict[str, str] = {
    "seq": "Row number in the whole record, from 0 (the chain's order).",
    "t": "When the row was written: Unix time in seconds, UTC.",
    "datetime": "The same moment as an ISO-8601 UTC timestamp.",
    "day": "The UTC day (the day file the row is in).",
    "sessions": "Research sessions open when the row was written, ids joined by ';' (empty: none).",
    "verified": "The row lies before any break in the chain (false: after a break, or written after the check).",
    "kind": "The row's kind (record.py lists them); in utterances: heard or said.",
    "who": "Who acted: a person's name as the world knows them (a pseudonym in a pseudonymised export), "
           "'entity' for the entity, empty for the system.",
    "tick": "The world's tick when the row was written, when there was one.",
    "forgotten": "Personal fields of this row that were forgotten on request (';'-joined; '@who' is who acted).",
    "speaker": "Who spoke: a person, 'entity' for its own words, or a film character when media is true.",
    "to": "Whom the words were addressed to, when the record says.",
    "text": "Exactly what was said ('[forgotten]' when forgotten).",
    "media": "The words came from a film or other media, not someone in the room.",
    "said_as": "For its own words: reply, speech or thought (a thought is not said aloud).",
    "distance": "How far away the speaker was (world units), when recorded.",
    "loudness": "How loud the words were, when recorded.",
    "verb": "The action's verb (world/api.py VERBS).",
    "target": "What or whom the action was for (an object id, a place or a person).",
    "move": "Movement asked for with the action.",
    "turn": "Turning asked for with the action.",
    "guided": "The action was guided (a person or a scenario steered it), not its own choice.",
    "behaviour": "The action's category for an ethogram: its verb, or move/turn when it only moved or turned, "
                 "none when it did nothing.",
    "valence": "Affect: how good or bad it felt (as the life reports it).",
    "arousal": "Affect: how activated it was.",
    "confidence": "Its measured confidence.",
    "disturbance": "Its measured disturbance.",
    "asleep": "It was asleep.",
    "night": "The night phase, when asleep.",
    "place": "Where it was.",
    "posture": "Its body's posture.",
    "holding": "What it held.",
    "label": "The marker's label.",
    "note": "The researcher's note.",
    "name": "The measure's, scenario's or life's name.",
    "version": "The measure's version (a new version is a new instrument).",
    "fork": "The fork a measure ran in, when it ran in one.",
    "provenance": "The provenance the row carried itself (JSON): code commit, dirty tree, checkpoint fingerprint.",
    "commit": "The code commit in effect when the row was written.",
    "dirty": "The working tree had uncommitted changes.",
    "checkpoint": "The checkpoint file's name.",
    "checkpoint_fingerprint": "The checkpoint's fingerprint in effect (record.fingerprint).",
    "phase": "The night's phase.",
    "summary": "What the night phase did.",
    "kept": "What the night phase kept.",
    "channel": "The welfare channel the rule watched.",
    "value": "The welfare channel's value when the rule fired.",
    "rule": "The welfare rule that fired.",
    "action": "What the welfare rule did.",
    "args": "The scenario's arguments (JSON).",
    "live": "The scenario or session was live (people present).",
    "id": "The session's id.",
    "title": "The session's title.",
    "protocol": "The protocol the session followed.",
    "participant_names": "The session's participants, ';'-joined (pseudonyms in a pseudonymised export).",
    "participant_roles": "Their roles, in the same order.",
    "participants": "How many participants the session listed.",
    "learn": "False: the night does not learn from what happened during the session.",
    "notes": "The session's notes.",
    "started": "When the session began (Unix seconds, UTC).",
    "ended": "When it ended (Unix seconds, UTC; empty while open).",
    "start": "When the session began (UTC).",
    "end": "When it ended (UTC).",
    "duration_s": "How long the session lasted, in seconds.",
    "end_reason": "Why it ended.",
    "ended_by": "Set when no person ended it: night (its night began, or it woke, with the session open), "
                "timeout (open longer than the life's longest session) or welfare (a welfare rule); empty "
                "when a person or a protocol ended it, and while it is open.",
    "open": "The session has not ended.",
    "first_seq": "The seq of its session.begin row.",
    "last_seq": "The seq of its session.end row.",
    "rows": "Rows in this export written while the session was open.",
    "source": "chain: the session's details come from its hash-chained session.begin row; file: only from "
              "sessions/<id>.json, which is not chained.",
    "meta": "Extra session details from the session file (JSON).",
}
#: Columns whose meaning depends on the table they are in.
_IN_TABLE: Dict[Tuple[str, str], str] = {
    ("utterances", "source"): "For a heard line, where its words came from: typed (a person typed them), speech "
                              "(a person's voice, recognised by the ASR host), household (the household's people), "
                              "world (a film, a scripted line, another being); empty when the row does not say.",
    ("utterances", "confidence"): "For a heard speech line, how sure the ASR host was of the words (0..1; "
                                  "docs/research/handbook.md); for its reply, the Mind's own confidence.",
    ("events", "data.source"): "For a heard row, where its words came from (typed, speech, household, world).",
    ("events", "data.confidence"): "For a heard speech row, how sure the ASR host was (0..1); for a reply, "
                                   "the Mind's own confidence.",
}
_PREFIXES = {
    "data.": "Data field '{rest}' of the row as written (JSON for lists and nested values).",
    "needs.": "Need '{rest}' (state.needs).",
    "interoception.": "Interoceptive channel '{rest}' (state.interoception).",
    "policy.": "Probability its policy gave action '{rest}' (state.policy).",
    "regions.": "Activity of brain region '{rest}' (state.regions).",
    "result.": "Result field '{rest}' of the measure.",
}
_TABLE_NOTES = {
    "events": "Every row of the record in the export's range, one per row.",
    "utterances": "Words heard and said (heard and said rows).",
    "actions": "What it did (action rows).",
    "states": "Its inside, sampled (state rows), nested fields flattened with dots.",
    "markers": "Researchers' markers.",
    "measures": "Measurements, results flattened.",
    "sessions": "One row per research session.",
    "nights": "Nights and their phases.",
    "welfare": "Welfare rules that fired.",
    "scenarios": "Scenarios a protocol ran.",
    "provenance": "Rows that said what produced the record (code commit, checkpoint).",
}


def describe_column(column: str, table: Optional[str] = None) -> str:
    """What a column of an exported table holds, in words: from the contract's descriptions
    for that table, for the column, or for its prefix, else a note that it is as the life
    wrote it."""
    if (table, column) in _IN_TABLE:
        return _IN_TABLE[(table, column)]
    if column in _KNOWN:
        return _KNOWN[column]
    for prefix, text in _PREFIXES.items():
        if column.startswith(prefix):
            return text.format(rest=column[len(prefix):])
    return f"Field '{column}' as the life wrote it (not described by the record's contract)."


def data_dictionary(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every column of every table: its type, how many cells hold a value, and what it is
    (``data_dictionary.csv``)."""
    rows = []
    for table, frame in tables.items():
        for column in frame.columns:
            rows.append({"table": table, "column": column, "dtype": str(frame[column].dtype),
                         "non_empty": int(frame[column].notna().sum()), "description": describe_column(column, table),
                         "table_description": _TABLE_NOTES.get(table, "")})
    return pd.DataFrame(rows, columns=["table", "column", "dtype", "non_empty", "description", "table_description"])


# ------------------------------------------------------------------ writing
def _csv_ready(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].map(lambda v: v.isoformat(timespec="milliseconds").replace("+00:00", "Z")
                                          if pd.notna(v) else "")
        elif out[column].dtype == object:
            out[column] = out[column].map(lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True)
                                          if isinstance(v, (dict, list)) else v)
    return out


def _parquet_ready(frame: pd.DataFrame) -> pd.DataFrame:
    """Columns of mixed types (a data field that is a number in one kind of row and
    text in another) as text, which Parquet can hold."""
    out = _csv_ready(frame)
    for column in out.columns:
        if out[column].dtype == object:
            kinds = {type(v) for v in out[column].dropna()}
            if len(kinds) > 1:
                out[column] = out[column].map(lambda v: None if v is None or v != v else str(v))
    return out


def parquet_available() -> bool:
    """Whether Parquet can be written here (pyarrow is installed)."""
    return importlib.util.find_spec("pyarrow") is not None


def manifest(data: ResearchData, files: Dict[str, str], parquet: bool, notes: Sequence[str] = ()) -> Dict[str, Any]:
    """What an export holds, for ``manifest.json``: when and by which code it was made, the
    record's chain verdict and head, the time range and filters, the provenance, whether it
    is pseudonymised, each table's size and columns, and each file's SHA-256."""
    first, last = data.time_range()
    commits = sorted({c for c in data.provenance.get("commit", pd.Series(dtype=object)).dropna()})
    prints = sorted({c for c in data.provenance.get("checkpoint_fingerprint", pd.Series(dtype=object)).dropna()})
    verdict = data.verdict
    out = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "generator": "brain.research.export",
        "analysis_code": provenance(),
        "record": {"folder": data.root.name, "chain": {"ok": verdict.ok, "rows": verdict.rows, "head": verdict.head,
                                                      "problem": verdict.problem, "verdict": verdict.describe()},
                   "head": data.head, "skipped_unreadable_lines": data.skipped},
        "time_range": {"first_t": first, "last_t": last, "first": _iso(first), "last": _iso(last)},
        "filters": {k: v for k, v in data.filters.items()},
        "provenance": {"commits": commits, "checkpoint_fingerprints": prints,
                       "rows": _csv_ready(data.provenance.drop(columns=["sessions", "verified"], errors="ignore"))
                       .to_dict(orient="records")},
        "pseudonymised": data.pseudonymised,
        "registry": {"people": len(data.registry),
                     "unregistered_names_replaced": data.unregistered if data.pseudonymised else None},
        "tables": {name: {"rows": int(len(frame)), "columns": [str(c) for c in frame.columns]}
                   for name, frame in data.tables().items()},
        "formats": ["csv"] + (["parquet"] if parquet else []),
        "files": files,
        "notes": list(notes),
    }
    if not verdict.ok:
        out["notes"].insert(0, "THE CHAIN DOES NOT VERIFY: rows from the break on have verified=false. "
                               + verdict.describe())
    return out


def export(data: ResearchData, out: Path, pseudonymised: bool = True, parquet: Optional[bool] = None) -> Dict[str, Any]:
    """Write every table as CSV (and Parquet when pyarrow is installed, unless
    ``parquet=False``), ``data_dictionary.csv`` and ``manifest.json`` into ``out``.
    Returns the manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = write_files(data, lambda name, payload: (out / name).write_bytes(payload), pseudonymised, parquet)
    return json.loads((out / "manifest.json").read_text()) if files else {}


def export_zip(data: ResearchData, pseudonymised: bool = True, parquet: Optional[bool] = None) -> bytes:
    """The same export as one zip, for a download."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        write_files(data, lambda name, payload: archive.writestr(name, payload), pseudonymised, parquet)
    return buffer.getvalue()


def write_files(data: ResearchData, put, pseudonymised: bool = True, parquet: Optional[bool] = None) -> Dict[str, str]:
    """Write the export through ``put(name, bytes)``: every table as CSV (and Parquet when
    asked and possible), the data dictionary and the manifest (pseudonymised first unless
    asked otherwise). Returns each file's SHA-256 (the manifest's own is left empty: it
    cannot hold its own hash)."""
    if pseudonymised:
        data = pseudonymise(data)
    parquet = parquet_available() if parquet is None else bool(parquet and parquet_available())
    files: Dict[str, str] = {}
    notes: List[str] = []

    def write(name: str, payload: bytes) -> None:
        put(name, payload)
        files[name] = hashlib.sha256(payload).hexdigest()

    tables = data.tables()
    for name, frame in tables.items():
        write(f"{name}.csv", _csv_ready(frame).to_csv(index=False).encode("utf-8"))
        if parquet:
            try:
                buffer = io.BytesIO()
                _parquet_ready(frame).to_parquet(buffer, index=False)
                write(f"{name}.parquet", buffer.getvalue())
            except Exception as error:  # noqa: BLE001 — the CSV is there; say why the Parquet is not
                notes.append(f"{name}.parquet not written: {type(error).__name__}: {error}")
    write("data_dictionary.csv", data_dictionary(tables).to_csv(index=False).encode("utf-8"))
    if not parquet:
        notes.append("Parquet not written: pyarrow is not installed (pip install pyarrow).")
    if data.pseudonymised:
        notes.append("Names are pseudonyms from the participants registry; U-numbers are people the registry "
                     "does not list, numbered afresh in each export.")
    else:
        notes.append("IDENTIFIED: this export holds people's names. Keep it on the Spark.")
    body = manifest(data, dict(files), parquet, notes)
    put("manifest.json", json.dumps(_finite(body), indent=1, ensure_ascii=False, allow_nan=False,
                                    default=_plain).encode("utf-8"))
    # The manifest lists every file's SHA-256 but its own, which it cannot hold.
    files["manifest.json"] = ""
    return files


def _finite(value: Any) -> Any:
    """JSON has no NaN: missing numbers are null."""
    if isinstance(value, float):
        return None if value != value or value in (float("inf"), float("-inf")) else value
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, np.generic):
        return _finite(value.item())
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def main(argv=None) -> int:
    """The command line: export the record (or some sessions, or a time window) into a
    folder."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.export",
                                     description="Export the research record as CSV (and Parquet), pseudonymised.")
    parser.add_argument("out", type=Path, help="the folder to write (made if missing)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder (or a fork's)")
    parser.add_argument("--session", action="append", default=None, help="only this session (repeatable)")
    parser.add_argument("--start", default=None, help="from this time (ISO, UTC, or Unix seconds)")
    parser.add_argument("--end", default=None, help="until this time")
    parser.add_argument("--identified", action="store_true", help="keep people's names (stays on the Spark)")
    parser.add_argument("--no-parquet", action="store_true", help="CSV only")
    parser.add_argument("--allow-broken", action="store_true", help="export even if the chain does not verify")
    parser.add_argument("--source", action="append", default=None, choices=HEARD_SOURCES,
                        help="only heard lines from this source (repeatable): typed, speech, household, world")
    parser.add_argument("--min-confidence", type=float, default=None, metavar="C",
                        help="leave out speech the ASR host recognised with a confidence below C (0..1)")
    args = parser.parse_args(argv)
    start = float(args.start) if args.start and args.start.replace(".", "", 1).isdigit() else args.start
    end = float(args.end) if args.end and args.end.replace(".", "", 1).isdigit() else args.end
    data = load(args.root, session=args.session, start=start, end=end, allow_broken=args.allow_broken,
                sources=args.source, min_confidence=args.min_confidence)
    body = export(data, args.out, pseudonymised=not args.identified, parquet=not args.no_parquet)
    print(f"{data.verdict.describe()}")
    print(f"wrote {len(body['files'])} files to {args.out} ({'pseudonymised' if body['pseudonymised'] else 'IDENTIFIED'})")
    for note in body["notes"]:
        print(f"  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
