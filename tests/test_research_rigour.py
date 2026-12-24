"""Research rigour: preregistration, blind coding and the study report, on made-up records.

A registration is a row in the chain written before the study's first session; a plan
changed afterwards, or a session that began before its registration, is caught. The
registered analysis reproduces numbers worked out by hand. Cohen's and Fleiss' kappa and
Krippendorff's alpha give the textbook answers. What coders see names no condition,
protocol or session. The coding page serves only the home network and only with the
token. The study report is one file that fetches nothing and renders in Chromium.
"""

from __future__ import annotations

import html as markup
import json
import os
import re
import shutil
import subprocess
import urllib.error
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")

from brain.research import _rigour as rg  # noqa: E402
from brain.research import coding as cd  # noqa: E402
from brain.research import prereg as pr  # noqa: E402
from brain.research import record as rec  # noqa: E402
from brain.research import study as st  # noqa: E402
from brain.research import synthetic_study as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STUDY = "mirror-mark-2027a"


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """The made-up mirror mark study, registered, run (13 sessions, one ended by a
    welfare rule) and coded blind by two researchers (read-only: copy to change)."""
    root = tmp_path_factory.mktemp("study") / "research"
    return ss.make_study(root)


def _copy(study, tmp_path) -> Path:
    root = tmp_path / "research"
    shutil.copytree(study["root"], root, ignore=shutil.ignore_patterns(".writer"))
    return root


# ------------------------------------------------------------------ registration
def test_the_registration_is_a_row_written_before_every_session(study, tmp_path):
    root = study["root"]
    assert rec.verify(root).ok
    regs = pr.registrations(root, STUDY)
    assert len(regs) == 1 and regs[0].action == "register" and regs[0].who == "R01"
    raw = ss.PLAN.read_bytes()
    assert regs[0].sha256 == rg.sha256(raw) and regs[0].plan_text == raw.decode() and regs[0].intact()
    row = next(r for r in rec.rows(root, kinds=["prereg"]))
    assert row["seq"] == regs[0].seq and "plan" not in (row.get("salt") or {})    # sealed as it is: never forgotten
    assert row["data"]["schemes"] == {"mark-behaviour": rg.sha256(ss.SCHEME.read_bytes())}
    for info in rec.list_sessions(root):
        assert info["first_seq"] > regs[0].seq and info["started"] >= regs[0].t
    check = pr.check_study(ss.PLAN, root)
    assert check.ok(), check.deviations
    assert check.file_matches is True and len(check.included) == 12 and len(check.excluded) == 1
    assert any("welfare" in r for r in check.excluded[0].excluded)
    named = {s.named for s in check.sessions}
    assert named == {True, False}                         # by meta.prereg, and by protocol after registration

    # once is enough; a changed plan needs --amend; a study whose sessions began cannot be registered
    copy = _copy(study, tmp_path)
    with pytest.raises(pr.PlanError, match="already registered"):
        pr.register(ss.PLAN, copy, who="R01", log=lambda text: None)
    shutil.copy(ss.SCHEME, tmp_path / "codes.toml")
    other = tmp_path / "plan.toml"
    other.write_text(ss.PLAN.read_text().replace("planned_sessions = 12", "planned_sessions = 10"))
    with pytest.raises(pr.PlanError, match="--amend"):
        pr.register(other, copy, who="R01", log=lambda text: None)
    with pytest.raises(pr.PlanError, match="pseudonym"):
        pr.register(other, copy, who="Anna", amend="fewer", log=lambda text: None)
    fresh = tmp_path / "fresh"
    clock = ss.Clock(ss.START)
    with rec.ResearchRecord(fresh, clock=clock, provenance_of={}) as record:
        ss.write_session(record, clock, np.random.default_rng(0), 1, name_study=True)
    with pytest.raises(pr.PlanError, match="registered before any session"):
        pr.register(ss.PLAN, fresh, log=lambda text: None)
    named_plan = tmp_path / "names.toml"
    (fresh / "participants.json").write_text(json.dumps(ss.REGISTRY))
    named_plan.write_text(ss.PLAN.read_text().replace('summary = """', 'summary = """Anna runs it. ', 1)
                          .replace(STUDY, "another-study"))
    with pytest.raises(pr.PlanError, match="names 1 person"):
        pr.register(named_plan, fresh, log=lambda text: None)


def test_a_changed_plan_and_an_amendment_are_deviations_and_the_registered_plan_runs(study, tmp_path):
    root = _copy(study, tmp_path)
    shutil.copy(ss.SCHEME, tmp_path / "codes.toml")
    changed = tmp_path / "plan.toml"
    changed.write_text(ss.PLAN.read_text().replace('alpha = 0.05\nminimum_effect = { dz = 0.5 }\npermutations = 20000\n'
                                                   'seed = 1', 'alpha = 0.2\nminimum_effect = { dz = 0.5 }\n'
                                                   'permutations = 20000\nseed = 1'))
    assert changed.read_text() != ss.PLAN.read_text()
    check = pr.check_study(changed, root)
    assert check.file_matches is False and not check.ok()
    assert any("has changed since it was registered" in d for d in check.deviations)
    assert check.plan.sha256 == rg.sha256(ss.PLAN.read_bytes())          # the registered text, from the record
    assert check.confirmatory[0].hypothesis.alpha == 0.05 and check.file_diff
    # an amendment after the sessions began: listed, and its changed hypotheses are exploratory
    pr.register(changed, root, who="R01", amend="a looser alpha", log=lambda text: None,
                writer=rg.RowWriter(root, clock=ss.Clock(ss.START + 86_400)))
    check = pr.check_study(changed, root)
    assert check.registration.action == "register"
    assert any("amended at seq" in d and "a looser alpha" in d for d in check.deviations)
    assert [r.hypothesis.id for r in check.exploratory] == ["H1"]
    assert all(r.label == pr.EXPLORATORY for r in check.exploratory)
    assert all(r.label == pr.CONFIRMATORY for r in check.confirmatory)
    extra = pr.explore(check, {"id": "X1", "statement": "Arousal is higher with the mirror shown.",
                               "measure": "state.arousal", "compare": {"a": "covered", "b": "visible"},
                               "design": "paired", "direction": "greater", "alpha": 0.05,
                               "minimum_effect": {"dz": 0.3}})
    assert extra.label == pr.EXPLORATORY and extra in check.exploratory and extra.difference > 0


def test_a_session_before_its_registration_and_one_beyond_the_stopping_rule_are_caught(tmp_path):
    root = tmp_path / "research"
    clock = ss.Clock(ss.START)
    rng = np.random.default_rng(1)
    plan = pr.load_plan(ss.PLAN)
    with rec.ResearchRecord(root, clock=clock, provenance_of={}) as record:
        early = ss.write_session(record, clock, rng, 0, name_study=True)["id"]        # before the plan
        clock.t += 600
        record.event("prereg", {"action": "register", "study": plan.study, "sha256": plan.sha256, "plan": plan.text,
                                "protocols": {}, "schemes": {}}, who="R01")
        for number in range(13):
            clock.t += 600
            ss.write_session(record, clock, rng, number + 1, name_study=False)
    check = pr.check_study(ss.PLAN, root)
    first = next(s for s in check.sessions if s.id == early)
    assert not first.included and "before registration" in first.excluded[0] and "seq" in first.excluded[0]
    assert any(early in d and "before the plan was registered" in d for d in check.deviations)
    assert len(check.included) == 12
    beyond = [s for s in check.sessions if any("stopping rule" in r for r in s.excluded)]
    assert len(beyond) == 1 and beyond[0].started == max(s.started for s in check.sessions)
    assert any("beyond the 12 planned" in d for d in check.deviations)


# ------------------------------------------------------------------ the analysis, by hand
HAND_PLAN = """
[study]
id = "hand-check"
title = "Numbers worked out by hand"
authors = ["R01"]
protocols = ["toy@1"]

[conditions.covered]
anchor = { kind = "marker", where = { label = "re:^covered" } }
end = 10

[conditions.visible]
anchor = { kind = "marker", where = { label = "re:^visible" } }
end = 10

[conditions.a]
session = { "meta.group" = "a" }

[conditions.b]
session = { "meta.group" = "b" }

[[hypotheses]]
id = "P"
statement = "More touches when it can see the mark (paired)."
measure = { kind = "measure", where = { name = "touches" }, field = "result.count", aggregate = "sum" }
compare = { a = "covered", b = "visible" }
design = "paired"
direction = "greater"
alpha = 0.05
minimum_effect = { dz = 0.5 }

[[hypotheses]]
id = "B"
statement = "Higher valence in group b (between sessions)."
measure = "state.valence"
compare = { a = "a", b = "b" }
design = "between"
direction = "greater"
alpha = 0.05
minimum_effect = { hedges_g = 0.5 }
permutations = 40000
seed = 3

[analysis]
planned_sessions = 10
stopping = "Ten sessions."
correction = "holm"
"""


def test_the_registered_analysis_reproduces_a_hand_computed_result(tmp_path):
    import math

    plan_path = tmp_path / "hand.toml"
    plan_path.write_text(HAND_PLAN)
    root = tmp_path / "research"
    clock = ss.Clock(ss.START)
    pr.register(plan_path, root, who="R01", writer=rg.RowWriter(root, clock=clock), log=lambda text: None)
    visible, covered = [3, 4, 2, 5], [1, 1, 2, 0]
    with rec.ResearchRecord(root, clock=clock, provenance_of={}) as record:
        for v, w in zip(visible, covered):
            clock.t += 100
            sid = record.begin("toy", protocol="toy@1")
            for label, count in (("visible", v), ("covered", w)):
                clock.t += 1
                record.mark(f"{label} begins")
                clock.t += 5
                record.event("measure", {"name": "touches", "result": {"count": count}})
                clock.t += 20
                record.event("measure", {"name": "touches", "result": {"count": 99}})    # outside its window
            record.end(sid, "done")
        for group, value in (("a", 1.0), ("a", 2.0), ("a", 3.0), ("b", 4.0), ("b", 5.0), ("b", 6.0)):
            clock.t += 100
            sid = record.begin("toy", protocol="toy@1", meta={"group": group})
            clock.t += 1
            record.event("state", {"valence": value})
            clock.t += 1
            record.end(sid, "done")
    check = pr.check_study(plan_path, root)
    assert check.ok() and len(check.included) == 10
    paired, between = check.confirmatory
    d = np.array(visible, float) - np.array(covered, float)                  # 2, 3, 0, 5
    assert paired.difference == pytest.approx(2.5)
    sd = math.sqrt(((d - 2.5) ** 2).sum() / 3)                              # sqrt(13 / 3)
    assert paired.effect == pytest.approx(2.5 / sd * (1 - 3 / (4 * 3 - 1)))   # dz, small-sample corrected
    assert paired.exact and paired.p == pytest.approx(2 / 16)               # all-plus, and the zero flipped
    assert between.difference == pytest.approx(3.0)
    assert between.effect_name == "hedges_g" and between.effect == pytest.approx(3.0 * (1 - 3 / 15))   # 2.4
    assert between.p == pytest.approx(1 / 20, abs=0.006)                    # one of the 20 relabellings
    # Holm: the smaller p (between) is doubled, the larger kept, and the order kept
    assert between.p_adjusted == pytest.approx(min(1, 2 * between.p))
    assert paired.p_adjusted == pytest.approx(max(2 * between.p, paired.p))
    assert paired.verdict == "not supported" and between.verdict == "not supported"
    assert paired.difference_ci[0] <= 2.5 <= paired.difference_ci[1]
    again = pr.check_study(plan_path, root)
    assert again.confirmatory[1].p == between.p and again.confirmatory[0].effect_ci == paired.effect_ci   # seeded


# ------------------------------------------------------------------ reliability
def test_kappa_and_alpha_match_the_textbook_examples():
    pairs = [("yes", "yes")] * 20 + [("yes", "no")] * 5 + [("no", "yes")] * 10 + [("no", "no")] * 15
    assert cd.cohen_kappa(pairs) == pytest.approx(0.4)                     # p_o 0.7, p_e 0.5
    fleiss = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
              [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert cd.fleiss_kappa(fleiss) == pytest.approx(0.210, abs=5e-4)        # Fleiss (1971), 14 raters
    n = None                                                                # Krippendorff (2011): 4 coders, 12 units
    units = list(zip([1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
                     [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n], [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]))
    assert cd.krippendorff_alpha(units) == pytest.approx(0.743, abs=5e-4)
    assert cd.krippendorff_alpha(units, "interval") == pytest.approx(0.849, abs=5e-4)
    binary = list(zip([0, 1, 0, 0, 0, 0, 0, 0, 1, 0], [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]))
    assert cd.krippendorff_alpha(binary) == pytest.approx(0.095, abs=5e-4)
    assert cd.cohen_kappa([("a", "a")] * 5) != cd.cohen_kappa([("a", "a")] * 5)     # undefined: NaN, not 1


def test_reliability_of_the_study_s_coding_and_its_disagreements(study):
    state = cd.CodingIndex(study["root"]).schemes["mark-behaviour"]
    assert state.coders() == ["R01", "R02"] and len(state.segments) == study["segments"] == 38
    stats = cd.reliability(state, "touches_mark", draws=500)
    both = [(state.value(s, "R01", "touches_mark"), state.value(s, "R02", "touches_mark")) for s in state.segments]
    assert stats.cohen == pytest.approx(cd.cohen_kappa(both))
    assert stats.alpha == pytest.approx(cd.krippendorff_alpha([list(p) for p in both]))
    assert stats.alpha_ci[0] <= stats.alpha <= stats.alpha_ci[1]
    assert all(d.resolved is not None for d in stats.disagreements)          # R03 settled each one
    count = cd.reliability(state, "forehead_touches", draws=0)
    assert count.metric == "interval"
    for d in stats.disagreements:                                           # agreed value: the resolution
        assert state.consensus(d.segment, "touches_mark") == study["truth"][d.segment]["touches_mark"]


# ------------------------------------------------------------------ blind
def _visible_text(html: str) -> str:
    html = re.sub(r"<style>.*?</style>|<script\b.*?</script>", " ", html, flags=re.S)
    return markup.unescape(re.sub(r"<[^>]+>", " ", html))


def _leaks(text: str, root: Path):
    sessions = rec.list_sessions(root)
    forbidden = [s["id"] for s in sessions] + ["mirror-mark", "mirror_mark", "mirror mark", "Mirror mark test",
                                                STUDY, "covered", "sham", "visible", "present", "condition 1",
                                                "condition 2", "condition 3", "Anna"]
    forbidden += [str(int(s["started"])) for s in sessions]
    return [word for word in forbidden if re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", text, re.I)]


def test_what_coders_see_hides_conditions_protocols_and_sessions(study, tmp_path):
    root = study["root"]
    state = cd.CodingIndex(root).schemes["mark-behaviour"]
    records = rg.Records(root)
    html = cd.sheet(state, "R02", records)
    text = _visible_text(html)
    assert _leaks(text, root) == []
    assert text.count("Segment ") >= 38 and "R01" in text                 # Anna as her pseudonym
    assert "Let's see: mirror ▒▒▒, mark ▒▒▒." in text                     # the condition said aloud, hidden
    assert "self:forehead" in text and "looking at" in text
    order_a, order_b = state.order_for("R01"), state.order_for("R02")
    assert sorted(order_a) == sorted(order_b) and order_a != order_b        # each coder's own order
    sessions = [state.segments[s].session for s in order_b]
    assert sessions != sorted(sessions, key=lambda sid: rec.session_info(root, sid)["started"])
    path = tmp_path / "sheet.html"
    path.write_text(html)
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.I)


def test_the_coding_page_serves_the_home_network_with_the_token_and_writes_rows(study, tmp_path):
    from fastapi.testclient import TestClient

    from brain.research.page import create_app

    root = _copy(study, tmp_path)
    app = create_app(root)
    token = (root / ".token").read_text().strip()
    good = {"Authorization": f"Bearer {token}"}
    away = TestClient(app, client=("8.8.8.8", 4000))
    home = TestClient(app, client=("192.168.1.20", 4000))
    paths = ["/api/coding/schemes", "/api/coding/mark-behaviour/segment?coder=R03",
             "/api/coding/mark-behaviour/reliability?coder=R01"]
    assert away.get("/coding").status_code == 403
    for path in paths:
        assert away.get(path, headers=good).status_code == 403, path
        assert home.get(path).status_code == 401, path
        assert home.get(path, headers={"Authorization": "Bearer " + "0" * len(token)}).status_code == 401, path
    assert away.post("/api/coding/mark-behaviour/judgements", headers=good, json={}).status_code == 403
    assert home.post("/api/coding/mark-behaviour/judgements", json={}).status_code == 401
    page = home.get("/coding")
    assert page.status_code == 200 and token not in page.text and "default-src 'none'" in page.headers[
        "content-security-policy"]
    assert '<a href="/coding">' in home.get("/").text
    listed = home.get("/api/coding/schemes?coder=R03", headers=good).json()["schemes"]
    assert listed == [{"id": "mark-behaviour", "version": "1", "segments": 38, "coders": 2, "done": 0}]
    view = home.get("/api/coding/mark-behaviour/segment?coder=R03", headers=good).json()
    assert view["position"] == 1 and view["of"] == 38 and view["mine"] is None
    assert _leaks(_visible_text(view["html"]), root) == [] and view["segment"] in view["html"]
    assert home.get("/api/coding/mark-behaviour/segment?coder=Anna", headers=good).status_code == 400
    assert home.get("/api/coding/mark-behaviour/reliability?coder=R03", headers=good).status_code == 409
    assert home.get("/api/coding/mark-behaviour/reliability?coder=R01", headers=good).status_code == 200
    codes = {"touches_mark": "yes", "inspects_reflection": "no", "forehead_touches": 2}
    bad = home.post("/api/coding/mark-behaviour/judgements", headers=good,
                    json={"coder": "R03", "segment": view["segment"], "codes": {**codes, "touches_mark": "maybe"}})
    assert bad.status_code == 400
    assert home.post("/api/coding/mark-behaviour/judgements", headers=good,
                     json={"coder": "Cleo", "segment": view["segment"], "codes": codes}).status_code == 400
    done = home.post("/api/coding/mark-behaviour/judgements", headers=good,
                     json={"coder": "R03", "segment": view["segment"], "codes": codes, "note": "clear"})
    assert done.status_code == 200 and done.json()["via"] == "record"
    row = list(rec.rows(root, kinds=["coding"]))[-1]
    assert row["who"] == "R03" and row["data"]["codes"] == codes and row["data"]["segment"] == view["segment"]
    assert rec.verify(root).ok
    after = home.get("/api/coding/mark-behaviour/segment?coder=R03", headers=good).json()
    assert after["position"] == 2 and after["coded"] == 1
    again = home.get("/api/coding/mark-behaviour/segment?coder=R03&at=1", headers=good).json()
    assert again["mine"]["codes"] == codes


def test_rows_go_through_the_life_when_it_holds_the_record(study, tmp_path, monkeypatch):
    """The life writes the record: a row goes to its API, and a life that does not take
    the kind yet gets it as a note holding its JSON, which is read back as the row."""
    root = _copy(study, tmp_path)
    life = rec.ResearchRecord(root, provenance_of={})
    calls = []

    def post(self, path, body):
        calls.append(path)
        if path == "/api/research/rows":
            raise urllib.error.HTTPError(path, 400, "kind 'coding' is not written through this call", {}, None)
        return life.event("note", {"text": body["text"]}, who=body["who"])

    monkeypatch.setattr(rg.RowWriter, "_post", post)
    try:
        state = cd.CodingIndex(root).schemes["mark-behaviour"]
        segment = state.order_for("R03")[0]
        row = cd.judge(state, "R03", segment, {"touches_mark": "no", "inspects_reflection": "no",
                                               "forehead_touches": 0}, root, rg.RowWriter(root))
        assert calls == ["/api/research/rows", "/api/research/notes"] and row["via"] == "note"
    finally:
        life.close()
    state = cd.CodingIndex(root).schemes["mark-behaviour"]
    assert state.judgements[segment]["R03"].codes["touches_mark"] == "no"
    assert rec.verify(root).ok


# ------------------------------------------------------------------ the study report
def _node():
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    for folder in filter(None, [os.environ.get("NODE_PATH", ""), "/opt/node22/lib/node_modules",
                                "/usr/lib/node_modules", "/usr/local/lib/node_modules"]):
        if (Path(folder) / "playwright").exists():
            return folder
    pytest.skip("playwright for node is not installed")


def test_the_study_report_is_self_contained_and_renders(study, tmp_path):
    out, markdown = tmp_path / "study.html", tmp_path / "study.md"
    assert st.main([str(ss.PLAN), "--root", str(study["root"]), "--out", str(out), "--markdown", str(markdown)]) == 0
    html = out.read_text()
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.I)
    assert "<link" not in html and "<script src" not in html and "@import" not in html
    for heading in ("Registration", "Sessions", "Confirmatory results", "Reliability of the blind coding",
                    "Deviations from the plan", "Record and provenance"):
        assert f"<h2>{heading}</h2>" in html, heading
    assert rg.sha256(ss.PLAN.read_bytes()) in html and rec.verify(study["root"]).head in html
    assert "Anna" not in _visible_text(html) and "Pseudonymised" in html
    text = markdown.read_text()
    assert "## Confirmatory results" in text and "| H1 |" in text and "## Deviations from the plan" in text
    shots = Path(os.environ.get("RIGOUR_SHOTS", tmp_path))
    shots.mkdir(parents=True, exist_ok=True)
    for scheme in ("light", "dark"):
        shot = shots / f"study-{scheme}.png"
        done = subprocess.run(["node", str(ROOT / "tests" / "research_report_shot.js"), str(out), str(shot), scheme],
                              capture_output=True, text=True, timeout=180, env=dict(os.environ, NODE_PATH=_node()))
        assert done.returncode == 0, done.stderr[-2000:]
        seen = json.loads(done.stdout.strip().splitlines()[-1])
        assert seen["errors"] == [] and seen["requests"] == [] and seen["overlaps"] == [] and seen["wide"] == [], seen
        assert seen["figures"] >= 6 and shot.stat().st_size > 50_000
