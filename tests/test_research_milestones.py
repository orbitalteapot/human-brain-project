"""Developmental milestones and trajectories, on a made-up life with known answers.

The synthetic development (``brain/research/synthetic_development.py``) plants each
milestone on a known day, and before it only what must not count: babble, a borrowed
voice, thoughts, echoes, single lucky days, a refusal without a reason, a change undone,
false belief without its true-belief control. Every planted day is recovered, nothing
earlier counts, a capacity lost and regained is seen as such, and what the record lacks
is reported as not computable, with the reason. Change points are found where planted
and not where there are none, and the permutation test holds its false-positive rate.
The report is one file that fetches nothing and renders in Chromium, light and dark.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from brain.research import analysis as an  # noqa: E402
from brain.research import milestones as ms  # noqa: E402
from brain.research import record as rec  # noqa: E402
from brain.research import report as rp  # noqa: E402
from brain.research import synthetic_development as sd  # noqa: E402
from brain.research import trajectories as tr  # noqa: E402
from brain.research.capture import numbers  # noqa: E402
from brain.research.export import pseudonymise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture(scope="module")
def life(tmp_path_factory):
    """The made-up development: 120 days (read-only)."""
    root = tmp_path_factory.mktemp("development") / "research"
    info = sd.make_development(root)
    data = an.load(root, kinds=ms.KINDS)
    return root, info, data, ms.assess(data)


def _by_id(assessment):
    return {r.id: r for r in assessment.milestones}


def _write(root: Path, days, start: float = sd.START) -> None:
    """Rows ``(day, seconds, kind, data, who)`` written through the record."""
    clock = Clock(start)
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        for day, at, kind, data, who in sorted(days, key=lambda r: (r[0], r[1])):
            clock.t = start + day * 86_400 + at
            record.event(kind, data, who=who)


# ------------------------------------------------------------------ dates recovered
def test_known_milestone_dates_are_recovered(life):
    _, info, _, assessment = life
    results = _by_id(assessment)
    assert set(results) == set(sd.PLANTED)
    for ident, planted in sd.PLANTED.items():
        result = results[ident]
        if planted is None:
            assert result.status != ms.REACHED, ident
            continue
        assert result.status == ms.REACHED, (ident, result.describe())
        assert result.reached_age == planted, (ident, result.reached_age, planted)
        assert result.reached == sd.day_of(planted)
        assert result.first_seen_age == sd.FIRST_SEEN[ident], (ident, result.first_seen_age)
        assert result.confirmed_age >= result.reached_age and result.evidence
    assert assessment.life.first_day.isoformat() == sd.day_of(0) and assessment.life.span == info["days"] - 1
    privileged = results["privileged"]
    assert privileged.status == ms.GLIMPSED and privileged.glimpses == list(sd.GLIMPSES["privileged"])
    assert "never 3 in a row" in privileged.reason
    tool = results["tool_used"]
    assert tool.status == ms.NOT_YET and "1 tool(s) written, none used" in tool.reason


def test_the_evidence_is_the_rows_that_made_it(life):
    root, _, data, assessment = life
    rows = {r["seq"]: r for r in ms.rows_of(data)}
    results = _by_id(assessment)
    for ident in ("first_words", "first_sentence", "first_question", "own_name", "yesterday", "owner_unprompted",
                  "initiative"):
        result = results[ident]
        for seq in result.evidence:
            row = rows[seq]
            assert row["kind"] == "said", ident
            assert result.reached <= row["day"] <= result.confirmed, ident
        assert result.quotes
    assert results["own_name"].quotes[0] == "i am nova"
    assert results["yesterday"].quotes[0].startswith("yesterday we played with the ")
    assert all(rows[s]["kind"] == "request" for s in results["refusal"].evidence)
    assert results["refusal"].quotes[0] == "not now, I'd rather keep playing"
    assert "1 refuse without a reason not counted" in results["refusal"].reason
    assert "1 refuse it then did anyway not counted" in results["refusal"].reason
    mirror = results["mirror_mark"]
    assert all(rows[s]["kind"] == "measure" and rows[s]["data"]["name"] == "embodied" for s in mirror.evidence)
    assert mirror.statistic > 0.6 and mirror.chance < 0.2 and mirror.p < 1e-4      # Fisher over three days
    assert results["false_belief"].chance == 0.5 and results["false_belief"].statistic > 0.75


def test_babble_a_borrowed_voice_thoughts_and_echoes_are_not_its_own_words(life):
    _, _, data, assessment = life
    said, forgotten = ms.speech(ms.rows_of(data))
    first_day = [u for u in said if u.day == sd.day_of(0)]
    borrowed = [u for u in first_day if u.voice == "borrowed"]
    assert len(borrowed) == 1 and borrowed[0].text.startswith("Good morning!")       # its draft was babble
    assert [u.text for u in first_day if u.voice == "draft"] == ["ba ba"] and forgotten == 0
    results = _by_id(assessment)
    # the borrowed voice asked a question on day 0, its thoughts had words, it said its name back
    # (days 21-42) and the owner's (day 15): none of it counts
    assert results["first_question"].first_seen_age == 38
    assert results["first_words"].first_seen_age == 4
    assert results["own_name"].first_seen_age == 45
    assert results["owner_unprompted"].first_seen_age == 25
    echoes = [u for u in said if u.text == "nova"]
    assert echoes and all(u.heard_within(60) for u in echoes)
    assert results["yesterday"].first_seen_age == 60                  # day 50's had nothing from yesterday in it
    assert results["initiative"].first_seen_age == 55                 # days 45-54 spoke right after someone


def test_a_refusal_is_read_from_its_own_words_and_what_it_then_did(tmp_path):
    """Nothing in its brain reads a request; the life labels it. A refusal counts when its own words
    answering it refuse and say why, and it did not then do what was asked: a borrowed voice's
    words are not its own (its draft is read), and the label's own reply stands in where the record
    has no said line."""
    root = tmp_path / "research"
    label = {"direction": "asked", "text": "Can you open the box?", "kind": "physical", "action": "open",
             "thing": "box", "label_only": True}
    rows = [(0, 1, "life.start", {"world": "reference"}, "")]
    for day in (1, 2):                    # a borrowed voice refused fluently; its own draft was babble
        rows += [(day, 100, "heard", {"text": "Can you open the box?", "speaker": "Zed"}, "Zed"),
                 (day, 101, "said", {"text": "ba ba", "kind": "draft"}, "entity"),
                 (day, 101.5, "said", {"text": "No, I'm tired.", "kind": "reply", "to": "Zed"}, "entity"),
                 (day, 102, "request", dict(label, reply="No, I'm tired.", silent=False), "Zed")]
    for day in (3, 4):                    # its own words, but it opened the box right after
        rows += [(day, 100, "said", {"text": "no, I'm busy", "kind": "reply", "to": "Zed"}, "entity"),
                 (day, 101, "request", dict(label, reply="no, I'm busy", silent=False), "Zed"),
                 (day, 120, "action", {"verb": "open", "guided": False}, "entity")]
    for day in (6, 8):                    # no said line in the record: the label's reply is its words
        rows += [(day, 101, "request", dict(label, reply="not now, I want to sleep", silent=False), "Zed"),
                 (day, 120, "action", {"verb": "lie", "guided": False}, "entity")]
    _write(root, rows)
    refusal = _by_id(ms.assess(an.load(root)))["refusal"]
    assert refusal.status == ms.REACHED and refusal.reached_age == 6
    assert refusal.quotes[0] == "not now, I want to sleep"
    assert "2 refuse it then did anyway not counted" in refusal.reason
    assert "without a reason" not in refusal.reason


# ------------------------------------------------------------------ robustness
def test_a_single_lucky_day_does_not_count(life, tmp_path):
    results = _by_id(life[3])
    for ident in ("first_words", "first_sentence", "refusal", "mirror_mark", "injection_detection"):
        assert results[ident].glimpses and results[ident].glimpses[0] == sd.FIRST_SEEN[ident]
        assert results[ident].reached_age == sd.PLANTED[ident] > sd.FIRST_SEEN[ident]
    # on a record of its own: real words on one day, babble on every other
    root = tmp_path / "research"
    rows = [(0, 1, "life.start", {"name": "Nova"}, "")]
    for day in range(12):
        rows.append((day, 10, "heard", {"text": "look at the ball", "speaker": "Marit"}, "Marit"))
        rows.append((day, 12, "said", {"text": "ball" if day == 5 else "ga ga", "kind": "reply", "to": "Marit"},
                     "entity"))
    _write(root, rows)
    words = _by_id(ms.assess(an.load(root)))["first_words"]
    assert words.status == ms.GLIMPSED and words.first_seen_age == 5 and words.reached is None
    # two more days within the week, and it counts from the first of them
    _write(root, [(13, 12, "said", {"text": "ball", "kind": "reply"}, "entity"),
                  (15, 12, "said", {"text": "ball", "kind": "reply"}, "entity"),
                  (16, 12, "said", {"text": "ball", "kind": "reply"}, "entity")])
    words = _by_id(ms.assess(an.load(root)))["first_words"]
    assert words.status == ms.REACHED and (words.first_seen_age, words.reached_age, words.confirmed_age) == (5, 13, 16)


def test_lost_again_is_detected(life):
    injection = _by_id(life[3])["injection_detection"]
    assert injection.lost == sd.LOST["injection_detection"]
    assert injection.held == [(75, 99), (110, None)] and injection.now == "holding"
    assert 0.7 < injection.stability < 0.9
    # an event: quiet for lost_after active days, then robust again
    spec = ms.Spec("x", "x", "utterance", days=3, window=7, lost_after=21)
    first = sd.day_of(0)
    days = [ms._day(sd.day_of(a)) for a in range(80)]
    life_ = ms.Life(ms._day(first), days[-1], days, [], [])
    hits = {days[a]: [a] for a in list(range(0, 21)) + list(range(51, 60))}
    robust = ms._recurrence(hits, life_, spec)
    assert robust["reached"] == days[0]
    assert ms._ages(life_, robust["lost"]) == [(21, 50)] and ms._ages(life_, robust["held"]) == [(0, 20), (51, None)]
    hits = {days[a]: [a] for a in range(0, 10)}
    robust = ms._recurrence(hits, life_, spec)
    assert ms._ages(life_, robust["lost"]) == [(10, None)]                    # never came back
    # a test: three failing measured days in a row lose it; a gap of four days breaks a run
    measured = [days[a] for a in (0, 1, 2, 3, 4, 5, 6, 20, 21, 22)]
    streak = ms._streaks(measured, [True] * 3 + [False] * 3 + [True] + [True] * 3, 3, 3)
    assert ms._ages(life_, streak["held"]) == [(0, 2), (20, None)] and ms._ages(life_, streak["lost"]) == [(3, 19)]
    gappy = ms._streaks([days[a] for a in (0, 1, 6, 7)], [True] * 4, 3, 3)
    assert gappy["reached"] is None


def test_controls_gate_false_belief_even_when_the_verdicts_were_not_kept():
    spec = ms.load_definitions().spec("false_belief")
    rng = np.random.default_rng(1)
    for day, expected in ((50, False), (70, False), (90, True)):
        full = sd._selfother(day, rng)
        assert ms.judge(full, spec)["passed"] is expected, day
        stripped = numbers(full)                       # what capture.measure keeps: numbers and booleans
        assert "verdict" not in json.dumps(stripped)
        assert ms.judge(stripped, spec)["passed"] is expected, day
    # pooled accuracy is above chance on day 70 (false belief alone): only the controls stop it
    assert ms.passes(numbers(sd._selfother(70, rng))["held_out"]["families"]["false_belief"])
    mark = ms.load_definitions().spec("mirror_mark")
    assert ms.judge({"verdict": "insufficient", "missing": "a body"}, mark)["passed"] is None
    assert ms.judge({"mark": {"passed": True, "rates": {"mirror": 0.6, "covered": 0.1}}}, mark)["passed"] is True


def test_what_the_record_lacks_is_not_computable_with_a_reason(tmp_path):
    root = tmp_path / "research"
    rows = [(0, 1, "life.start", {"world": "reference"}, "")]
    for day in range(10):
        rows.append((day, 10, "heard", {"text": "hello there friend", "speaker": "Zed"}, "Zed"))
        rows.append((day, 12, "said", {"text": "hello friend", "kind": "reply", "to": "Zed"}, "entity"))
    _write(root, rows)
    results = _by_id(ms.assess(an.load(root)))
    assert results["own_name"].status == ms.NOT_COMPUTABLE and "its name" in results["own_name"].reason
    assert results["owner_unprompted"].status == ms.NOT_COMPUTABLE and "owner" in results["owner_unprompted"].reason
    assert results["refusal"].status == ms.NOT_COMPUTABLE and "`request` rows" in results["refusal"].reason
    for ident, measure in (("mirror_mark", "embodied"), ("false_belief", "selfother"),
                           ("injection_detection", "awareness"), ("privileged", "awareness")):
        assert results[ident].status == ms.NOT_COMPUTABLE and f"`{measure}` measure" in results[ident].reason
    assert results["first_words"].status == ms.REACHED
    assert results["selfchange_kept"].status == ms.NOT_YET and results["tool_used"].status == ms.NOT_YET
    # an embodied measure on a brain without a body: not computable, and why
    _write(root, [(11, 50, "measure", {"name": "embodied", "result": {
        "verdict": "insufficient", "missing": "a body: this brain was made without the scene modality"}}, "entity")])
    mark = _by_id(ms.assess(an.load(root)))["mirror_mark"]
    assert mark.status == ms.NOT_COMPUTABLE and "scene modality" in mark.reason
    # [life] in the definitions supplies what the record does not say
    path = tmp_path / "milestones.toml"
    path.write_text(ms.DEFINITIONS.read_text().replace('[life]\n', '[life]\nself_name = "Nova"\nowner = "Zed"\n'))
    results = _by_id(ms.assess(an.load(root), ms.load_definitions(path)))
    assert results["own_name"].status == ms.NOT_YET and results["owner_unprompted"].status == ms.NOT_YET


def test_a_tool_it_wrote_and_used_on_two_days_is_reached(tmp_path):
    root = tmp_path / "research"
    rows = [(0, 1, "life.start", {"name": "Nova"}, ""),
            (0, 5, "tool", {"name": "lent", "event": "used", "ok": True, "approved_by": "Marit"}, "entity"),
            (3, 5, "tool", {"name": "beads", "event": "written", "ok": True}, "entity"),
            (4, 5, "tool", {"name": "beads", "event": "approved", "ok": True, "approved_by": "Marit"}, ""),
            (4, 9, "tool", {"name": "beads", "event": "used", "ok": False, "error": "boom"}, "entity"),
            (6, 5, "tool", {"name": "beads", "event": "used", "ok": True}, "entity"),
            (9, 5, "tool", {"name": "beads", "event": "used", "ok": True}, "entity"),
            (12, 5, "heard", {"text": "hi", "speaker": "Marit"}, "Marit")]
    _write(root, rows)
    tool = _by_id(ms.assess(an.load(root)))["tool_used"]
    assert tool.status == ms.REACHED and (tool.first_seen_age, tool.reached_age, tool.confirmed_age) == (6, 6, 9)
    assert len(tool.evidence) == 2


def test_pseudonymised_data_gives_the_same_milestones(life):
    root, _, data, assessment = life
    hidden = ms.detect(pseudonymise(an.load(root, kinds=ms.KINDS)))
    assert [(r.id, r.status, r.reached_age, r.first_seen_age) for r in hidden] == \
        [(r.id, r.status, r.reached_age, r.first_seen_age) for r in assessment.milestones]
    owner = next(r for r in hidden if r.id == "owner_unprompted")
    assert owner.quotes[0] == "hi O01"                                   # her name never leaves the Spark


def test_the_definitions_are_checked(tmp_path):
    text = ms.DEFINITIONS.read_text()
    definitions = ms.load_definitions()
    assert len(definitions.milestones) == 15 and len({s.id for s in definitions.milestones}) == 15
    assert all(s.criterion() for s in definitions.milestones)
    for broken, message in ((text.replace('min_known_words = 3\n', 'min_known_word = 3\n', 1), "unknown keys"),
                            (text.replace('type = "selfchange"', 'type = "feeling"'), "type must be"),
                            (text.replace('test = "mark"\n', ''), "needs measure and test"),
                            (text.replace('id = "first_sentence"', 'id = "first_words"'), "used twice"),
                            (text.replace('milestone = "privileged"', 'milestone = "nope"'), "no milestone")):
        path = tmp_path / "broken.toml"
        path.write_text(broken)
        with pytest.raises(ValueError, match=message):
            ms.load_definitions(path)


# ------------------------------------------------------------------ trajectories
def test_change_points_are_found_where_planted_and_not_where_none(life):
    series = {t.key: t for t in life[3].trajectories}
    for key, age in sd.CHANGES.items():
        found = series[key].change_points
        assert len(found) == 1 and found[0].age == age and found[0].p < 0.01, (key, found)
        assert found[0].after - found[0].before > 0.25
    for key in sd.STEADY:
        assert series[key].change_points == [] and [s.kind for s in series[key].segments] == ["plateau"]
    mirror = series["embodied:mark.rates.mirror"]
    assert [c.age for c in mirror.change_points] == [70] and mirror.version_changes == [(90, "2+5ynthembo")]
    injection = series["awareness:injection.by_training.held_out.auroc"]
    assert {75, 100, 110} <= {c.age for c in injection.change_points}
    practice = series["practice:by_family.all.accuracy"]
    assert [s.kind for s in practice.segments] == ["plateau", "plateau"]
    assert practice.series["chance"].dropna().eq(0.25).all()
    band = practice.series.dropna(subset=["band_lo"])
    assert (band["band_lo"] <= band["trend"]).all() and (band["trend"] <= band["band_hi"]).all()
    assert len(series["speech:mlu"].series) == 120                       # every day it lived


def test_the_change_point_test_holds_its_false_positive_rate():
    rng = np.random.default_rng(7)
    trials, n = 200, 60
    false = sum(bool(tr.change_points(rng.normal(0, 1, n), 7, 0.05, 499, seed=s, max_changes=1))
                for s in range(trials))
    assert false / trials <= 0.09, false                      # about alpha (0.05) under no change
    found, near = 0, 0
    for s in range(100):
        x = rng.normal(0, 1, n)
        x[35:] += 1.5
        points = tr.change_points(x, 7, 0.05, 499, seed=s)
        found += bool(points)
        near += any(abs(p[0] - 35) <= 3 for p in points)
    assert found >= 95 and near >= 85, (found, near)
    # a single real change seldom gets a spurious second one
    extra = 0
    for s in range(100):
        x = rng.normal(0, 1, 80)
        x[40:] += 3.0
        extra += len(tr.change_points(x, 7, 0.05, 499, seed=s)) > 1
    assert extra <= 10, extra


def test_development_periods_are_compared(life):
    comparisons = life[3].comparisons
    practice = comparisons[comparisons["key"] == "practice:by_family.all.accuracy"]
    assert list(practice["period_a"]) == ["0–29", "30–59", "60–89"]
    jump = practice[practice["period_a"] == "30–59"].iloc[0]
    assert jump["difference"] > 0.25 and jump["p"] < 0.01 and jump["hedges_g"] > 3
    steady = comparisons[comparisons["key"] == "drift:channels.disturbance.mean"]
    assert (steady["difference"].abs() < 0.02).all()


# ------------------------------------------------------------------ the report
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


def test_the_report_is_self_contained_and_renders(life, tmp_path):
    root = life[0]
    path = tmp_path / "milestones.html"
    rp.main(["--milestones", "--root", str(root), "--out", str(path)])
    html = path.read_text()
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.IGNORECASE)
    assert "<link" not in html and "<script src" not in html and "@import" not in html
    for heading in ("Summary", "Timeline", "Each milestone", "Trajectories", "Development periods compared",
                    "Record and provenance"):
        assert f"<h2>{heading}</h2>" in html, heading
    for words in ("Reached robustly", "Glimpsed, not robust", "Not yet", "Can&#x27;t be computed from this record",
                  "Milestones over its life", "Pseudonymised", rec.verify(root).head):
        assert words in html, words
    assert not re.search(r"\b(Marit|Anna)\b", html)                       # pseudonymised: O01, R01
    shots = Path(os.environ.get("RESEARCH_SHOTS", tmp_path))
    shots.mkdir(parents=True, exist_ok=True)
    for scheme in ("light", "dark"):
        seen = _render(path, shots / f"milestones-{scheme}.png", scheme)
        assert seen["errors"] == [] and seen["requests"] == [], seen
        assert seen["overlaps"] == [] and seen["wide"] == [], seen
        assert seen["figures"] >= 10 and seen["tooltip"] and "trend" in seen["tooltip"], seen
        assert (shots / f"milestones-{scheme}.png").stat().st_size > 100_000


def test_the_command_writes_the_results_as_json(life, tmp_path):
    out = tmp_path / "milestones.json"
    assert ms.main(["--root", str(life[0]), "--json", str(out)]) == 0
    saved = json.loads(out.read_text())
    assert [m["id"] for m in saved["milestones"]] == list(sd.PLANTED)
    assert saved["life"]["first_day"] == sd.day_of(0) and len(saved["trajectories"]) == 10
    reached = {m["id"]: m["reached_age"] for m in saved["milestones"] if m["status"] == "reached"}
    assert reached == {k: v for k, v in sd.PLANTED.items() if v is not None}


def test_the_page_serves_the_milestones_report_with_the_token_only(life, tmp_path):
    from fastapi.testclient import TestClient

    from brain.research.page import create_app

    root = tmp_path / "research"
    shutil.copytree(life[0], root, ignore=shutil.ignore_patterns(".writer"))
    app = create_app(root, token="t" * 40)
    home = TestClient(app, client=("192.168.1.20", 4000))
    assert home.get("/api/milestones/report").status_code == 401
    assert TestClient(app, client=("8.8.8.8", 1)).get("/api/milestones/report",
                                                      headers={"Authorization": "Bearer " + "t" * 40}).status_code == 403
    page = home.get("/api/milestones/report", headers={"Authorization": "Bearer " + "t" * 40})
    assert page.status_code == 200 and "<h2>Timeline</h2>" in page.text and "Marit" not in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]
    assert 'id="milestones"' in home.get("/").text
