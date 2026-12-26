"""Analysing the research record: the tables, the derived measures, the exports, the
reports and the page, on records written through ``ResearchRecord``.

Known data gives known answers: marker-locked averages and response latencies are
checked against values worked out by hand. The permutation test is uniform when there
is nothing to find and small when there is. A pseudonymised export holds no
participant's name in any file, and forgotten words stay forgotten. A report is one
file that fetches nothing, renders in Chromium without errors or overlapping labels,
and the page serves only the home network, and only with the token.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from brain.research import analysis as an  # noqa: E402
from brain.research import export as ex  # noqa: E402
from brain.research import record as rec  # noqa: E402
from brain.research import report as rp  # noqa: E402
from brain.research import synthetic  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
#: Names of people in the synthetic record (Zed is added by a test, unregistered).
NAMES = ("Anna", "Ben", "Marit", "Zed")


class Clock:
    def __init__(self, t: float = 1_767_600_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _write(root: Path, rows, clock: Clock = None) -> Clock:
    """Rows ``(t, kind, data, who)`` appended to a record at ``root``."""
    clock = clock or Clock()
    base = clock.t
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        for t, kind, data, who in rows:
            clock.t = base + t
            record.event(kind, data, who=who)
    return clock


@pytest.fixture(scope="module")
def life(tmp_path_factory):
    """A synthetic life of three days, with Ben forgotten (read-only: copy to change)."""
    root = tmp_path_factory.mktemp("life") / "research"
    info = synthetic.make_record(root, forget="Ben")
    return root, info


def _copy(life, tmp_path) -> Path:
    root = tmp_path / "research"
    shutil.copytree(life[0], root, ignore=shutil.ignore_patterns(".writer"))
    return root


# ------------------------------------------------------------------ tables
def test_tables_have_the_right_rows_and_columns(life):
    root, info = life
    data = an.load(root)
    assert data.verdict.ok
    everything = list(rec.rows(root))
    assert len(data.events) == len(everything) == data.verdict.rows
    kinds = pd.Series([r["kind"] for r in everything]).value_counts()
    assert len(data.utterances) == kinds["heard"] + kinds["said"]
    assert len(data.actions) == kinds["action"]
    assert len(data.states) == kinds["state"]
    assert len(data.markers) == kinds["marker"] == 7
    assert len(data.measures) == kinds["measure"] == 6
    assert len(data.nights) == 3 and len(data.welfare) == 1 and len(data.scenarios) == 3
    for name, frame in data.tables().items():
        if name != "sessions":
            assert {"seq", "t", "datetime", "day", "sessions", "verified"} <= set(frame.columns), name
    assert {"kind", "who", "tick", "forgotten", "data.text", "data.valence"} <= set(data.events.columns)
    assert {"speaker", "to", "text", "media", "said_as"} <= set(data.utterances.columns)
    assert {"verb", "target", "move", "turn", "guided", "behaviour"} <= set(data.actions.columns)
    states = set(data.states.columns)
    assert {"valence", "arousal", "confidence", "disturbance", "place", "holding", "needs.energy", "needs.company",
            "interoception.surprise", "policy.wave", "regions.self_system"} <= states
    assert {"name", "version", "result.words", "result.touched_mark", "commit", "checkpoint_fingerprint"} <= \
        set(data.measures.columns)
    assert str(data.events["datetime"].dt.tz) == "UTC"
    assert data.events["seq"].tolist() == list(range(len(everything)))
    assert data.events["verified"].all()

    # sessions come from the chain; a forgotten participant list stays forgotten
    sessions = data.sessions.set_index("id")
    assert list(sessions.index) == info["sessions"]
    assert (sessions["source"] == "chain").all()
    first = sessions.loc[info["sessions"][0]]
    assert first["participant_names"] == rec.FORGOTTEN                  # the file still names Ben
    assert sessions.loc[info["sessions"][1], "participant_names"] == "Anna"
    assert not sessions.loc[info["sessions"][1], "learn"]                # day 2 asked not to be learned from
    assert first["duration_s"] == pytest.approx(700.0)
    # the vocabulary measure carries the checkpoint of the night it was measured in
    vocabulary = data.measures[data.measures["name"] == "vocabulary"].iloc[0]
    assert vocabulary["checkpoint_fingerprint"] == f"{2:024x}"


def test_filters_by_session_window_and_kind(life):
    root, info = life
    sid = info["sessions"][1]
    data = an.load(root, session=sid)
    assert len(data.sessions) == 1 and data.sessions.iloc[0]["id"] == sid
    for name in ("events", "utterances", "states", "markers"):
        frame = getattr(data, name)
        assert len(frame) and frame["sessions"].str.split(";").map(lambda ids: sid in ids).all(), name
    assert data.events.iloc[0]["kind"] == "session.begin" and data.events.iloc[-1]["kind"] == "session.end"
    assert len(data.provenance) and data.provenance.iloc[0]["kind"] in ("life.start", "record.open")
    assert an.load(root).subset(session=sid).events["seq"].tolist() == data.events["seq"].tolist()

    start = synthetic.START + 86_400
    window = an.load(root, start=start, end=start + 300)
    assert window.events["t"].between(start, start + 300, inclusive="left").all()
    iso = an.load(root, start="2027-01-06T13:58:00Z", end="2027-01-06T14:03:00Z")
    assert iso.events["seq"].tolist() == window.events["seq"].tolist()
    states = an.load(root, kinds=["state"])
    assert set(states.events["kind"]) == {"state"} and states.utterances.empty and len(states.sessions) == 3


def test_a_broken_chain_is_reported_and_refused_unless_allowed(life, tmp_path):
    root = _copy(life, tmp_path)
    path = rec.day_files(root)[1]
    lines = path.read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if json.loads(line)["kind"] == "state")
    row = json.loads(lines[at])
    row["data"]["valence"] = 0.99                                       # a state it was not in
    lines[at] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(an.BrokenRecord) as refused:
        an.load(root)
    assert not refused.value.verdict.ok and "do not match its hash" in str(refused.value)
    data = an.load(root, allow_broken=True)
    assert not data.verdict.ok
    broken = data.events[data.events["seq"] == row["seq"]].index[0]
    assert data.events["verified"].iloc[:broken].all()
    assert not data.events["verified"].iloc[broken:].any()
    assert len(data.events) == data.verdict.rows + (len(data.events) - broken)
    body = ex.export(data, tmp_path / "out")
    assert body["record"]["chain"]["ok"] is False
    assert body["notes"][0].startswith("THE CHAIN DOES NOT VERIFY")
    assert "BROKEN" in rp.development_report(data)


def test_a_line_still_being_written_is_not_a_break(life, tmp_path):
    root = _copy(life, tmp_path)
    with rec.day_files(root)[-1].open("a") as handle:
        handle.write('{"seq": 99999, "t": 1')                         # the writer, mid-line
    assert not rec.verify(root).ok
    verdict = an.check(root)
    assert verdict.ok and verdict.rows == rec.verify(life[0]).rows
    assert len(an.load(root).events) == verdict.rows
    assert an.check(root, anchor=verdict.head).ok
    assert not an.check(root, anchor="f" * 64).ok


def test_overlapping_sessions_end_where_they_ended(tmp_path):
    """A session still open when another ends is not ended by that row (it carries
    both ids), with or without the session files."""
    root = tmp_path / "research"
    clock = Clock()
    with rec.ResearchRecord(root, clock=clock, provenance_of={}) as record:
        outer = record.begin("outer", participants=[{"name": "Anna", "role": "researcher"}])
        clock.t += 5
        inner = record.begin("inner")
        clock.t += 5
        record.event("state", {"valence": 0.2}, who="entity")
        record.end(inner, reason="done")
        clock.t += 5
        brief = record.begin("brief")
        clock.t += 1
        record.end(brief)
    for folder in (root, tmp_path / "no-files"):
        if folder != root:
            shutil.copytree(root, folder, ignore=shutil.ignore_patterns(".writer", "sessions"))
        sessions = an.load(folder).sessions.set_index("title")
        assert bool(sessions.loc["outer", "open"]) and math.isnan(sessions.loc["outer", "duration_s"]), folder
        assert sessions.loc["inner", "duration_s"] == pytest.approx(5.0)
        assert sessions.loc["brief", "duration_s"] == pytest.approx(1.0)
        assert sessions.loc["outer", "participant_names"] == "Anna"
    inner_rows = an.load(root, session=inner).events
    assert inner_rows["kind"].tolist() == ["session.begin", "state", "session.end"]
    assert an.load(root, session=outer).events["kind"].tolist() == ["session.begin"] * 2 + ["state", "session.end", "session.begin", "session.end"]


# ------------------------------------------------------------------ derived measures
def _locked_life(root: Path) -> an.ResearchData:
    """States every second from 0 to 200 s; markers at 50 s ("first") and 150 s
    ("second"). Valence is 0 before each marker, 1 after the first and 3 after the
    second, back to 0 at 100 s; samples from 160 to 170 s are missing."""
    rows = []
    for t in range(0, 201):
        if 160 < t < 170:
            continue
        valence = 1.0 if 50 <= t < 100 else 3.0 if t >= 150 else 0.0
        rows.append((t, "state", {"valence": valence, "arousal": t / 100}, "entity"))
    rows += [(50, "marker", {"label": "first"}, "Anna"), (150, "marker", {"label": "second"}, "Anna")]
    rows.sort(key=lambda r: (r[0], r[1] != "marker"))
    _write(root, rows)
    return an.load(root)


def test_marker_locked_averages_known_data(tmp_path):
    data = _locked_life(tmp_path / "research")
    locked = an.marker_locked(data, ["valence"], before=10, after=20, step=1)
    at = locked.summary.set_index("offset")
    assert at.loc[-5.0, "mean"] == 0 and at.loc[-5.0, "sd"] == 0 and at.loc[-5.0, "n"] == 2
    assert at.loc[0.0, "mean"] == pytest.approx(2.0)
    assert at.loc[5.0, "mean"] == pytest.approx(2.0)
    assert at.loc[5.0, "sd"] == pytest.approx(math.sqrt(2))          # 1 and 3
    assert at.loc[5.0, "sem"] == pytest.approx(1.0)
    assert at.loc[15.0, "n"] == 1 and at.loc[15.0, "mean"] == 1.0    # the second marker's gap is left empty
    assert len(locked.traces) == 2 * 31
    half = an.marker_locked(data, ["valence"], before=1, after=1, step=0.5).summary.set_index("offset")
    assert half.loc[-0.5, "mean"] == pytest.approx((0.5 + 1.5) / 2)  # interpolated between samples
    first = an.marker_locked(data, ["valence"], before=10, after=20, label="^first$").summary.set_index("offset")
    assert first.loc[5.0, "mean"] == 1.0 and first.loc[5.0, "n"] == 1
    base = an.marker_locked(data, ["arousal"], before=10, after=10, baseline=True).summary.set_index("offset")
    # arousal rises 0.01 a second: at the marker it is 0.055 above its mean over the ten seconds before
    assert base.loc[0.0, "mean"] == pytest.approx(0.055)
    assert base.loc[0.0, "sd"] == pytest.approx(0.0, abs=1e-12)


def _conversation(root: Path) -> an.ResearchData:
    rows = [
        (10, "heard", {"text": "hello", "speaker": "Anna"}, "Anna"),
        (12.5, "said", {"text": "hello Anna", "to": "Anna", "kind": "reply"}, "entity"),       # 2.5 s
        (20, "heard", {"text": "hi there", "speaker": "Ben"}, "Ben"),
        (21, "heard", {"text": "and me", "speaker": "Anna"}, "Anna"),
        (23, "said", {"text": "hi Ben", "to": "Ben", "kind": "reply"}, "entity"),              # Ben 3 s
        (30, "said", {"text": "you too", "to": "Anna", "kind": "reply"}, "entity"),            # Anna 9 s
        (40, "heard", {"text": "look", "speaker": "Anna"}, "Anna"),
        (42, "heard", {"text": "a ball", "speaker": "Anna"}, "Anna"),
        (45, "said", {"text": "ball", "to": "Anna", "kind": "reply"}, "entity"),               # 3 s, 5 s since first
        (50, "heard", {"text": "of all the gin joints", "speaker": "Rick", "media": True}, ""),  # a film: no prompt
        (51, "said", {"text": "ball red", "kind": "thought"}, "entity"),                        # a thought: no answer
        (60, "heard", {"text": "where is it", "speaker": "Ben"}, "Ben"),
        (61.5, "said", {"text": "there"}, "entity"),                                            # no "to": Ben, 1.5 s
        (100, "heard", {"text": "bye", "speaker": "Anna"}, "Anna"),                             # never answered
        (200, "heard", {"text": "still there?", "speaker": "Ben"}, "Ben"),
        (300, "said", {"text": "yes", "to": "Ben"}, "entity"),                                  # too late: unanswered
    ]
    _write(root, rows)
    return an.load(root)


def test_response_latency_and_turns_on_known_data(tmp_path):
    data = _conversation(tmp_path / "research")
    delays = an.latency(data, max_wait=60)
    got = [(r.person, r.n_heard, None if math.isnan(r.latency_s) else round(r.latency_s, 6), r.answered)
           for r in delays.itertuples()]
    assert got == [("Anna", 1, 2.5, True), ("Ben", 1, 3.0, True), ("Anna", 1, 9.0, True), ("Anna", 2, 3.0, True),
                   ("Ben", 1, 1.5, True), ("Anna", 1, None, False), ("Ben", 1, None, False)]
    assert delays.loc[3, "since_first_s"] == pytest.approx(5.0)
    assert "Rick" not in set(delays["person"])
    talk = an.turns(data, gap=60).set_index("person")
    assert talk.loc["Anna", "heard"] == 5 and talk.loc["Anna", "said_to"] == 3
    assert talk.loc["Anna", "answered"] == 3 and talk.loc["Anna", "prompts"] == 4
    assert talk.loc["Anna", "median_latency_s"] == pytest.approx(3.0)
    assert talk.loc["Ben", "answered"] == 2 and talk.loc["Ben", "prompts"] == 3
    # Ben: 20 heard | 23 said | 60 heard | 61.5 said || (gap) 200 heard || (gap) 300 said
    assert talk.loc["Ben", "conversations"] == 3 and talk.loc["Ben", "entity_initiated"] == 1
    assert talk.loc["Ben", "exchanges"] == 2


def _heard_from(root: Path) -> None:
    """Heard lines from every source, a recognised one the host was unsure of, and a row
    whose world did not say where it came from."""
    with rec.ResearchRecord(root, clock=Clock(), provenance_of={"commit": "test"}) as record:
        sid = record.begin("voices", participants=[{"name": "Anna", "role": "researcher"}])
    rows = [
        (10, "heard", {"text": "hello", "speaker": "Anna"}, "Anna"),                                # no source given
        (12, "said", {"text": "hello Anna", "to": "Anna", "kind": "reply", "confidence": 0.2}, "entity"),
        (20, "heard", {"text": "is the kettle on?", "speaker": "Anna", "source": "speech", "confidence": 0.82},
         "Anna"),
        (22, "said", {"text": "it is", "to": "Anna", "kind": "reply"}, "entity"),
        (30, "heard", {"text": "thank you for watching", "speaker": "Anna", "source": "speech",
                       "confidence": 0.21}, "Anna"),
        (31, "heard", {"text": "maybe", "speaker": "Anna", "source": "speech"}, "Anna"),      # no confidence given
        (40, "heard", {"text": "tea?", "speaker": "Marit", "source": "household"}, "Marit"),
        (50, "heard", {"text": "I typed this", "speaker": "Anna", "source": "typed"}, "Anna"),
        (52, "said", {"text": "I read it", "to": "Anna", "kind": "reply"}, "entity"),
        (60, "heard", {"text": "of all the gin joints", "speaker": "Rick", "media": True, "source": "world"}, ""),
    ]
    clock = _write(root, rows, Clock(1_767_600_001.0))
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        clock.t += 1
        record.end(sid)
    return sid


def test_heard_lines_can_be_filtered_by_source_and_confidence(tmp_path):
    root = tmp_path / "research"
    sid = _heard_from(root)
    data = an.load(root)
    utter = data.utterances.set_index("text")
    assert utter.loc["hello", "source"] == "" and math.isnan(utter.loc["hello", "confidence"])
    assert utter.loc["is the kettle on?", "source"] == "speech" and utter.loc["is the kettle on?", "confidence"] == 0.82
    assert utter.loc["hello Anna", "confidence"] == 0.2                     # a reply's own: never filtered

    def heard(d):
        return d.utterances.loc[d.utterances["kind"] == "heard", "text"].tolist()

    everything = heard(data)
    sure = an.load(root, min_confidence=0.5)
    assert heard(sure) == [t for t in everything if t != "thank you for watching"]
    assert len(sure.utterances[sure.utterances["kind"] == "said"]) == 3
    assert "thank you for watching" not in set(sure.events["data.text"].dropna())
    assert len(sure.events) == len(data.events) - 1 and sure.filters["min_confidence"] == 0.5
    assert heard(data.subset(min_confidence=0.5)) == heard(sure)
    assert heard(an.load(root, min_confidence=0.9)) == heard(sure)[:1] + heard(sure)[2:]   # 0.82 goes too
    assert heard(an.load(root, sources=["speech"])) == ["is the kettle on?", "thank you for watching", "maybe"]
    assert heard(an.load(root, sources=["", "typed"])) == ["hello", "I typed this"]       # "": rows naming none
    assert heard(an.load(root, sources="speech", min_confidence=0.5)) == ["is the kettle on?", "maybe"]
    # The measures run on what is left; the same session reads the same.
    kept = an.load(root, session=sid, min_confidence=0.5)
    assert heard(kept) == heard(sure) and an.turns(kept).set_index("person").loc["Anna", "heard"] == 4
    assert an.latency(kept)["answered"].sum() == 3


def test_rows_without_a_source_still_analyse(tmp_path):
    """Heard rows without ``source`` and ``confidence`` (a world that did not give them) load,
    their measures run, a filter leaves their lines alone, and the export and report work."""
    root = tmp_path / "research"
    data = _conversation(root)
    assert set(data.utterances["source"]) == {""} and data.utterances["confidence"].isna().all()
    for filtered in (an.load(root, min_confidence=0.99), data.subset(min_confidence=0.99)):
        assert filtered.utterances["seq"].tolist() == data.utterances["seq"].tolist()
        assert an.latency(filtered).equals(an.latency(data)) and an.turns(filtered).equals(an.turns(data))
    assert an.load(root, sources=["typed"]).utterances["kind"].eq("said").all()     # no heard row says typed
    out = tmp_path / "export"
    ex.export(data, out)
    assert {"source", "confidence"} <= set(pd.read_csv(out / "utterances.csv", nrows=0).columns)
    assert an.daily(data)["rows"].sum() == len(data.events)


def test_the_export_and_the_report_show_source_and_confidence(tmp_path):
    root = tmp_path / "research"
    sid = _heard_from(root)
    out = tmp_path / "export"
    assert ex.main([str(out), "--root", str(root), "--min-confidence", "0.5", "--no-parquet"]) == 0
    utter = pd.read_csv(out / "utterances.csv", keep_default_na=False)
    assert "thank you for watching" not in set(utter["text"]) and "maybe" in set(utter["text"])
    assert set(utter.loc[utter["kind"] == "heard", "source"]) == {"", "speech", "household", "typed", "world"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["filters"]["min_confidence"] == 0.5
    dictionary = pd.read_csv(out / "data_dictionary.csv").set_index(["table", "column"])["description"]
    assert "ASR host" in dictionary[("utterances", "confidence")] and "typed" in dictionary[("utterances", "source")]
    assert dictionary[("sessions", "source")].startswith("chain:")            # the sessions' own, unchanged
    html = rp.session_report(an.load(root, session=sid), sid)
    assert "speech 0.21, unsure" in html and "speech 0.82<" in html and ">household<" in html
    assert "speech 0.82, unsure" not in html
    # The research page: its report shows them; its export can leave the unsure speech out.
    from fastapi.testclient import TestClient

    from brain.research.page import create_app

    app = create_app(root)
    good = {"Authorization": f"Bearer {(root / '.token').read_text().strip()}"}
    home = TestClient(app, client=("192.168.1.20", 4000))
    assert "speech 0.21, unsure" in home.get(f"/api/sessions/{sid}/report", headers=good).text
    zipped = home.get(f"/api/export.zip?session={sid}&min_confidence=0.5", headers=good)
    assert zipped.status_code == 200
    utter = zipfile.ZipFile(io.BytesIO(zipped.content)).read("utterances.csv").decode()
    assert "watching" not in utter and "kettle" in utter
    assert home.get("/api/export.zip?min_confidence=high", headers=good).status_code == 422


def test_time_in_place_ethogram_and_attention_on_known_data(tmp_path):
    rows = [(t, "state", {"place": "kitchen" if t < 10 or t >= 100 else "hall"}, "entity")
            for t in list(range(0, 15)) + list(range(100, 105))]
    rows += [(1, "action", {"verb": "wave", "target": "Anna"}, "entity"),
             (2, "action", {"verb": "wave", "target": "Anna"}, "entity"),
             (3, "action", {"verb": "none", "move": 0.5, "target": "Anna"}, "entity"),
             (4, "action", {"verb": "none", "turn": -0.3}, "entity"),
             (5, "action", {"verb": "none"}, "entity"),
             (6, "action", {"verb": "grab", "target": "ball"}, "entity"),
             (7, "heard", {"text": "hi", "speaker": "Anna"}, "Anna")]
    rows.sort(key=lambda r: r[0])
    _write(tmp_path / "research", rows)
    data = an.load(tmp_path / "research")
    places = an.time_in_place(data).set_index("place")
    # kitchen: 0..9 (10 s) and 100..104 (4 s + the last sample's 1 s); hall: 10..13 (4 s) and 14 -> 100 capped at 3 s
    assert places.loc["kitchen", "seconds"] == pytest.approx(15.0) and places.loc["kitchen", "visits"] == 2
    assert places.loc["hall", "seconds"] == pytest.approx(7.0) and places.loc["hall", "visits"] == 1
    assert places["fraction"].sum() == pytest.approx(1.0)
    gram = an.ethogram(data).set_index("behaviour")["count"].to_dict()
    assert gram == {"wave": 2, "move": 1, "turn": 1, "none": 1, "grab": 1}
    toward = an.attention(data).set_index("target")
    assert toward.loc["Anna", "actions"] == 3 and toward.loc["Anna", "moving_toward"] == 1
    assert bool(toward.loc["Anna", "person"]) and not bool(toward.loc["ball", "person"])


def test_development_follows_each_measure_across_days(life):
    data = an.load(life[0])
    table = an.development(data)
    words = table[(table["name"] == "vocabulary") & (table["field"] == "words")]
    assert words["day"].tolist() == ["2027-01-05", "2027-01-06", "2027-01-07"]
    assert words["mean"].tolist() == [14, 19, 24] and (words["versions"] == "1").all()
    touched = table[(table["name"] == "mirror_mark") & (table["field"] == "touched_mark")]
    assert touched["mean"].tolist() == [0.0, 1.0, 1.0]                  # booleans count as 0/1
    days = an.daily(data).set_index("day")
    assert days.loc["2027-01-05", "heard_people"] == 9 and days.loc["2027-01-06", "sessions_begun"] == 1


# ------------------------------------------------------------------ comparisons
def test_the_permutation_test_is_uniform_without_an_effect_and_small_with_one():
    rng = np.random.default_rng(1234)
    ps = np.array([an.compare(rng.normal(0, 1, 15), rng.normal(0, 1, 15), permutations=200, seed=i).p
                   for i in range(300)])
    assert 0.42 < ps.mean() < 0.58
    assert 0.01 < (ps < 0.05).mean() < 0.10
    grid = np.sort(ps)
    ks = np.max(np.abs(grid - np.arange(1, len(grid) + 1) / len(grid)))
    assert ks < 0.1, ks                                                  # close to uniform

    a, b = rng.normal(0, 1, 30), rng.normal(1.5, 1, 30)
    clear = an.compare(a, b, permutations=2000, seed=0)
    assert clear.p < 0.01 and clear.p >= 1 / 2001
    assert clear.difference == pytest.approx(b.mean() - a.mean())
    assert 0.9 < clear.hedges_g < 2.5 and clear.cliffs_delta > 0.5
    assert an.compare(a, b, permutations=2000, seed=0).p == clear.p       # seeded: the same p
    blocked = an.compare(np.repeat(a, 5), np.repeat(b, 5), permutations=2000, seed=0, block=5)
    assert blocked.p < 0.01 and blocked.block == 5 and "not independent" in blocked.describe()
    assert an.cliffs_delta(np.array([1, 2, 3]), np.array([4, 5, 6])) == 1.0
    assert an.cliffs_delta(np.array([4, 5, 6]), np.array([1, 2, 3])) == -1.0
    assert an.cliffs_delta(np.array([1, 2]), np.array([1, 2])) == 0.0


def test_sessions_compare_by_sample_or_by_session(life):
    root, info = life
    data = an.load(root)
    first, last = info["sessions"][0], info["sessions"][2]
    by_sample = an.compare_sessions(data, first, last, "valence", permutations=500, block=10)
    assert by_sample.n_a == by_sample.n_b == len(an.load(root, session=first).states)
    assert by_sample.mean_b > by_sample.mean_a and by_sample.p < 0.05
    by_session = an.compare_sessions(data, [first], [last], "valence", unit="session", permutations=500)
    assert by_session.n_a == by_session.n_b == 1 and by_session.p == 1.0   # one session each: nothing to say
    with pytest.raises(KeyError):
        an.compare_sessions(data, first, last, "no-such-column")


# ------------------------------------------------------------------ exports
def _with_a_stranger(life, tmp_path) -> Path:
    """The synthetic life, plus a visitor nobody registered, who names others."""
    root = _copy(life, tmp_path)
    last = max(r["t"] for r in rec.rows(root))
    _write(root, [(1, "heard", {"text": "I'm Zed, a friend of anna and BEN", "speaker": "Zed"}, "Zed"),
                  (2, "said", {"text": "hello Zed", "to": "Zed"}, "entity"),
                  (3, "action", {"verb": "wave", "target": "Zed"}, "entity")], Clock(last))
    return root


def _names_in(text: str):
    return [name for name in NAMES if re.search(rf"(?<!\w){name}(?!\w)", text, re.IGNORECASE)]


def test_a_pseudonymised_export_holds_no_participant_name_anywhere(life, tmp_path):
    root = _with_a_stranger(life, tmp_path)
    data = an.load(root)
    forgotten = int((data.utterances["text"] == rec.FORGOTTEN).sum())
    assert forgotten > 0
    out = tmp_path / "export"
    body = ex.export(data, out)
    files = sorted(out.iterdir())
    assert {p.name for p in files} >= {f"{t}.csv" for t in an.TABLES} | {"data_dictionary.csv", "manifest.json"}
    for path in files:
        assert _names_in(path.read_text(encoding="utf-8")) == [], path.name
    utterances = pd.read_csv(out / "utterances.csv")
    assert int((utterances["text"] == rec.FORGOTTEN).sum()) == forgotten  # forgotten stays forgotten
    assert "Hello little one, I'm R01." in set(utterances["text"])
    assert "I'm U01, a friend of R01 and G01" in set(utterances["text"])
    assert {"R01", "H01", "U01", "entity", "Rick"} <= set(utterances["speaker"])   # a film character keeps its name
    assert body["pseudonymised"] is True and body["registry"]["unregistered_names_replaced"] == 1
    archive = zipfile.ZipFile(io.BytesIO(ex.export_zip(data)))
    for name in archive.namelist():
        assert _names_in(archive.read(name).decode("utf-8")) == [], name
    html = rp.session_report(an.load(root, session=life[1]["sessions"][0]), life[1]["sessions"][0])
    assert _names_in(html) == [] and rec.FORGOTTEN in html
    assert _names_in(rp.development_report(data)) == []
    identified = tmp_path / "identified"
    ex.export(data, identified, pseudonymised=False)
    assert "Anna" in (identified / "utterances.csv").read_text()
    assert "IDENTIFIED" in json.loads((identified / "manifest.json").read_text())["notes"][-1]


def test_the_export_has_a_dictionary_and_a_manifest(life, tmp_path):
    root, info = life
    data = an.load(root, session=info["sessions"][0])
    out = tmp_path / "export"
    body = ex.export(data, out)
    dictionary = pd.read_csv(out / "data_dictionary.csv")
    for table in an.TABLES:
        columns = list(pd.read_csv(out / f"{table}.csv", nrows=0).columns)
        described = dictionary[dictionary["table"] == table]
        assert columns == described["column"].tolist(), table
        assert described["description"].str.len().gt(10).all()
    manifest = json.loads((out / "manifest.json").read_text())
    verdict = rec.verify(root)
    assert manifest["record"]["chain"] == {"ok": True, "rows": verdict.rows, "head": verdict.head, "problem": "",
                                           "verdict": verdict.describe()}
    assert manifest["record"]["head"]["hash"] == verdict.head
    assert manifest["filters"]["session"] == [info["sessions"][0]]
    assert manifest["time_range"]["first"].startswith("2027-01-05T13:58")
    assert manifest["provenance"]["commits"] == [synthetic.COMMIT]
    assert f"{1:024x}" in manifest["provenance"]["checkpoint_fingerprints"]
    assert manifest["tables"]["markers"]["rows"] == 3
    for name, digest in manifest["files"].items():
        import hashlib
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    if ex.parquet_available():
        assert (out / "states.parquet").exists() and "parquet" in manifest["formats"]
    else:
        assert manifest["formats"] == ["csv"] and any("pyarrow" in note for note in manifest["notes"])
    assert body == manifest


def test_a_forks_record_uses_the_main_registry(tmp_path):
    main = tmp_path / "research"
    main.mkdir()
    (main / "participants.json").write_text(json.dumps(synthetic.REGISTRY))
    fork = tmp_path / "experiments" / "e1" / "research"
    _write(fork, [(1, "heard", {"text": "hi, Anna here", "speaker": "Anna"}, "Anna")])
    data = an.load(fork)
    assert data.registry["Anna"]["pseudonym"] == "R01"
    assert ex.pseudonymise(data).utterances["text"].tolist() == ["hi, R01 here"]
    alone = tmp_path / "alone"
    _write(alone, [(1, "heard", {"text": "hi, Anna here", "speaker": "Anna"}, "Anna")])
    assert ex.pseudonymise(an.load(alone)).utterances["text"].tolist() == ["hi, U01 here"]   # no registry: still no name


# ------------------------------------------------------------------ reports
def _node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    for root in filter(None, [os.environ.get("NODE_PATH", ""), "/opt/node22/lib/node_modules",
                              "/usr/lib/node_modules", "/usr/local/lib/node_modules"]):
        if (Path(root) / "playwright").exists():
            return root
    pytest.skip("playwright for node is not installed")


def _render(html_path: Path, shot: Path, scheme: str) -> dict:
    out = subprocess.run(["node", str(ROOT / "tests" / "research_report_shot.js"), str(html_path), str(shot), scheme],
                         capture_output=True, text=True, timeout=180, env=dict(os.environ, NODE_PATH=_node()))
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _participant_rows(html: str):
    card = html[html.index("<h2>Participants</h2>"):html.index("<h2>Timeline</h2>")]
    return {cells[0]: cells for cells in (re.findall(r"<td[^>]*>(.*?)</td>", row)
                                          for row in re.findall(r"<tr>(.*?)</tr>", card)) if cells}


def test_the_participants_consent_column_says_their_consent(life, tmp_path):
    root, info = life
    sid = info["sessions"][1]
    shown = {}
    for identified in (False, True):
        path = tmp_path / f"session-{identified}.html"
        rp.main([sid, "--root", str(root), "--out", str(path)] + (["--identified"] if identified else []))
        shown[identified] = _participant_rows(path.read_text())
    header = ["person", "in session as", "registry role", "consent"]
    assert all(f'scope="col">{name}</th>' in path.read_text() for name in header)
    from brain.research.participants import CONSENT_VERSION

    agreed = rp._consent({"role": "researcher", "consent": {"text_version": "2"}})   # Anna's, in the registry
    assert agreed == f"version {CONSENT_VERSION}"
    assert shown[True]["Anna"][2:4] == ["researcher", agreed]
    assert shown[True]["Marit"][2:4] == ["household", "not needed"]
    assert shown[False]["R01"][3] == agreed and shown[False]["H01"][3] == "not needed"
    assert rp._consent({"role": "guest", "consent": None, "withdrawn": None}) == "none recorded"
    assert rp._consent({"role": "guest", "consent": {"text_version": CONSENT_VERSION}}) == f"version {CONSENT_VERSION}"
    assert rp._consent({"role": "guest", "consent": {"text_version": "0"}, "withdrawn": None}) \
        == f"version 0 (out of date: version {CONSENT_VERSION} now)"
    assert rp._consent({"role": "guest", "consent": {"text_version": "2"}, "withdrawn": "2027-02-01"}) \
        == "withdrawn 2027-02-01"
    assert rp._consent({}) == ""


def test_the_session_report_is_self_contained_and_renders(life, tmp_path):
    root, info = life
    sid = info["sessions"][0]
    path = tmp_path / "session.html"
    rp.main([sid, "--root", str(root), "--out", str(path)])
    html = path.read_text()
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.IGNORECASE)
    assert "<link" not in html and "<script src" not in html and "@import" not in html
    for heading in ("Participants", "Timeline", "Transcript", "Its inside, over the session", "Around the markers",
                    "What it did, and where", "Measures", "Welfare", "Record and provenance"):
        assert f"<h2>{heading}</h2>" in html, heading
    assert rec.verify(root).head in html and "Pseudonymised" in html
    shots = Path(os.environ.get("RESEARCH_SHOTS", tmp_path))
    shots.mkdir(parents=True, exist_ok=True)
    for scheme in ("light", "dark"):
        seen = _render(path, shots / f"session-{scheme}.png", scheme)
        assert seen["errors"] == [] and seen["requests"] == [], seen
        assert seen["overlaps"] == [] and seen["wide"] == [], seen
        assert seen["figures"] >= 8 and seen["tooltip"] and "valence" in seen["tooltip"]
        assert (shots / f"session-{scheme}.png").stat().st_size > 50_000


def test_the_development_report_is_self_contained_and_renders(life, tmp_path):
    path = tmp_path / "development.html"
    rp.main(["--development", "--root", str(life[0]), "--out", str(path)])
    html = path.read_text()
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.IGNORECASE)
    assert "vocabulary: words" in html and "Median response latency per day" in html
    seen = _render(path, tmp_path / "development.png", "dark")
    assert seen["errors"] == [] and seen["requests"] == [] and seen["overlaps"] == [], seen
    assert seen["figures"] >= 6


def test_record_text_cannot_inject_markup_into_a_report(tmp_path):
    root = tmp_path / "research"
    clock = Clock()
    with rec.ResearchRecord(root, clock=clock, provenance_of={}) as record:
        sid = record.begin("<b>title</b>", participants=[{"name": "Anna", "role": "researcher"}])
        clock.t += 1
        record.event("heard", {"text": "</script><script>alert(1)</script><img src=x onerror=alert(2)>",
                               "speaker": "Anna"}, who="Anna")
        clock.t += 1
        record.mark('"><svg onload=alert(3)>', who="Anna")
        clock.t += 1
        record.event("state", {"valence": 0.1}, who="entity")
        clock.t += 1
        record.end(sid)
    html = rp.session_report(an.load(root, session=sid), sid)
    assert "<script>alert" not in html and "<img src=x" not in html and "<svg onload" not in html
    assert "&lt;/script&gt;&lt;script&gt;alert(1)" in html


# ------------------------------------------------------------------ the page
def test_the_page_serves_only_the_home_network_and_only_with_the_token(life, tmp_path):
    from fastapi.testclient import TestClient

    from brain.research.page import create_app

    root = _copy(life, tmp_path)
    assert not (root / ".token").exists()
    app = create_app(root)
    token = (root / ".token").read_text().strip()
    assert len(token) >= 32 and stat.S_IMODE((root / ".token").stat().st_mode) == 0o600
    assert create_app(root) is not None and (root / ".token").read_text().strip() == token   # reused
    sid = life[1]["sessions"][0]
    good = {"Authorization": f"Bearer {token}"}
    away = TestClient(app, client=("8.8.8.8", 4000))
    for path in ("/", "/api/head", "/api/sessions", f"/api/sessions/{sid}/report", "/api/export.zip"):
        assert away.get(path, headers=good).status_code == 403, path
    home = TestClient(app, client=("192.168.1.20", 4000))
    assert home.get("/").status_code == 200 and "Research token" in home.get("/").text
    assert token not in home.get("/").text
    for path in ("/api/head", "/api/verify", "/api/sessions", f"/api/sessions/{sid}/report",
                 "/api/development/report", "/api/export.zip"):
        assert home.get(path).status_code == 401, path
        assert home.get(path, headers={"Authorization": "Bearer " + "0" * len(token)}).status_code == 401, path
        assert home.get(path, headers={"Authorization": token}).status_code == 401, path
    head = home.get("/api/head", headers=good).json()
    assert head["chain"]["ok"] and head["chain"]["head"] == rec.verify(root).head == head["head"]["hash"]
    listed = home.get("/api/sessions", headers=good).json()
    assert [s["id"] for s in listed["sessions"]] == life[1]["sessions"] and listed["pseudonymised"]
    assert _names_in(json.dumps(listed)) == []
    report = home.get(f"/api/sessions/{sid}/report", headers=good)
    assert report.status_code == 200 and "<h2>Timeline</h2>" in report.text and _names_in(report.text) == []
    assert "default-src 'none'" in report.headers["content-security-policy"]
    zipped = home.get(f"/api/export.zip?session={sid}", headers=good)
    assert zipped.status_code == 200 and zipped.headers["content-type"] == "application/zip"
    archive = zipfile.ZipFile(io.BytesIO(zipped.content))
    assert "manifest.json" in archive.namelist()
    assert all(_names_in(archive.read(n).decode()) == [] for n in archive.namelist())
    assert home.get(f"/api/sessions/{sid}/report?identified=1", headers=good).status_code == 403
    assert home.get("/api/sessions/nope/report", headers=good).status_code == 404
    assert TestClient(create_app(root, allow_identified=True), client=("10.0.0.5", 1)).get(
        f"/api/sessions/{sid}/report?identified=1", headers=good).text.count("Anna") > 0
    assert TestClient(app, client=("100.100.1.2", 1)).get("/api/head", headers=good).status_code == 200  # overlay

    path = rec.day_files(root)[0]                          # the record is changed: reports are refused
    lines = path.read_text().splitlines()
    row = json.loads(lines[5])
    row["t"] += 1
    lines[5] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    assert not home.get("/api/verify", headers=good).json()["chain"]["ok"]
    assert home.get(f"/api/sessions/{sid}/report", headers=good).status_code == 409
    assert home.get(f"/api/sessions/{sid}/report?allow_broken=1", headers=good).status_code == 200


def test_a_chart_across_many_days_keeps_to_a_few_date_labels():
    """The development report's charts over 120 days drew a label a week, overlapping into
    a smear; over a life of years it would be one a week for years. Days now step up to a
    year, so a chart keeps to its count, and says the year once it spans most of one."""
    import datetime as dt

    from brain.research._charts import time_ticks

    start = dt.datetime(2027, 3, 1, tzinfo=dt.timezone.utc).timestamp()
    for days in (10, 120, 400, 3 * 365):
        ticks = time_ticks(start, start + days * 86400, count=7, days=True)
        assert 1 <= len(ticks) <= 7, (days, ticks)
    labels = [label for _, label in time_ticks(start, start + 3 * 365 * 86400, count=7, days=True)]
    assert all(len(label) == 10 and label[:2] == "20" for label in labels), labels
    assert [label for _, label in time_ticks(start, start + 120 * 86400, count=7, days=True)][0].count("-") == 1
