"""Where capture, protocols and governance meet (``docs/research/contract.md``):

* the life's research API takes a protocol's rows (``POST /api/research/rows``) and only
  those, and serves the newest welfare alerts;
* sustained pain ends the session (reason ``welfare``), and a live protocol in progress
  stops at once, asking nothing more of the being;
* after such a stop no research session may begin (423, and the record itself refuses)
  until after its next night: the night's report, inside its night by the writer's clock,
  lifts the pause, and so does the owner's ``resume``; the pause survives a restart;
* a participant who withdrew is refused; a name the registry does not have is noted;
* a protocol and a session are learned from unless they say otherwise, and a protocol
  run with neither ``--fork`` nor ``--live`` runs on a fork.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from brain.research import protocol as P
from brain.research.capture import Capture, research_token
from brain.research.client import ResearchAPIError, ResearchClient
from brain.research.participants import Registry
from brain.research.record import (ParticipantRefused, ResearchPaused, ResearchRecord, list_sessions,
                                   pause_of, rows, session_rows, verify)
from test_research_protocols import Serving


class Clock:
    """Record time that moves only when told: state rows 5 s apart in an instant."""

    def __init__(self):
        self.now = time.time()

    def __call__(self) -> float:
        return self.now


def _life(root: Path, clock=None) -> Capture:
    """The record as a life holds it: open, its token made, the welfare rules watching."""
    record = ResearchRecord(root, clock=clock or time.time, provenance_of={"commit": "test"})
    research_token(root)
    capture = Capture(record, log=lambda *_: None)
    capture.watch_welfare(log=lambda *_: None)
    return capture


def _app(capture: Capture):
    from brain.interface.server import create_app

    return create_app(research=capture)


def _client(app, host: str = "192.168.1.20"):
    from fastapi.testclient import TestClient

    return TestClient(app, client=(host, 50000))


def _auth(root: Path) -> dict:
    return {"Authorization": f"Bearer {research_token(root)}"}


def _next_night(after: float) -> float:
    """02:00 in the house's time (Europe/Oslo) on the first night after ``after``."""
    import datetime as dt
    from zoneinfo import ZoneInfo

    oslo = ZoneInfo("Europe/Oslo")
    day = dt.datetime.fromtimestamp(after, oslo).date() + dt.timedelta(days=1)
    return dt.datetime.combine(day, dt.time(2, 0), tzinfo=oslo).timestamp()


def _pain(capture: Capture, clock: Clock, samples: int = 8, step: float = 5.0) -> None:
    """Sustained pain, as the life samples it: pain 0.9 every ``step`` seconds."""
    for _ in range(samples):
        clock.now += step
        capture.state({"needs": {"pain": 0.9}, "valence": -0.2, "arousal": 0.4})


# ------------------------------------------------------------------ the rows call
def test_the_api_takes_a_protocols_rows_and_only_those(tmp_path):
    root = tmp_path / "research"
    capture = _life(root)
    home, auth = _client(_app(capture)), _auth(root)
    sid = home.post("/api/research/sessions", headers=auth, json={"title": "battery"}).json()["id"]
    took = home.post("/api/research/rows", headers=auth, json={
        "kind": "measure", "data": {"name": "drift", "result": {"rise": 0.1}, "fork": True},
        "who": "", "tick": 12})
    assert took.status_code == 200, took.text
    row = took.json()
    assert row["kind"] == "measure" and row["session"] == sid and row["tick"] == 12 and "salt" not in row
    step = home.post("/api/research/rows", headers=auth, json={
        "kind": "protocol.step", "data": {"protocol": "x@1", "index": 1, "do": "wait"}, "who": "Anna"})
    assert step.status_code == 200 and step.json()["who"] == "Anna"
    for body in ({"kind": "heard", "data": {"text": "words it never heard"}},      # the life's own
                 {"kind": "session.begin", "data": {"id": "s-x", "title": "x"}},  # its own call
                 {"kind": "measure", "data": {"result": {}}},                    # no name
                 {"kind": "measure", "data": {"name": "x"}, "tick": "soon"},
                 {"kind": "scenario", "data": []}):
        refused = home.post("/api/research/rows", headers=auth, json=body)
        assert refused.status_code == 400, body
    assert home.post("/api/research/rows", json={"kind": "measure", "data": {"name": "x"}}).status_code == 401
    outside = _client(_app(capture), host="8.8.4.4")
    assert outside.post("/api/research/rows", headers=auth,
                        json={"kind": "measure", "data": {"name": "x"}}).status_code == 403
    capture.close()
    assert [r["kind"] for r in rows(root, session=sid)] == ["session.begin", "measure", "protocol.step"]
    assert verify(root).ok


# ------------------------------------------------------------------ a welfare stop
WAITS = """
[protocol]
name = "long-wait"
version = "1"
description = "It waits a minute with Anna, then she marks the moment."

[[participants]]
name = "Anna"
role = "researcher"

[[steps]]
do = "begin"
title = "A long wait"

[[steps]]
do = "wait"
seconds = 60

[[steps]]
do = "marker"
label = "after the wait"
who = "Anna"

[[steps]]
do = "end"
"""


def test_pain_ends_the_session_and_stops_a_live_protocol_at_once(tmp_path):
    from brain.research.targets import LiveTarget

    root, clock = tmp_path / "research", Clock()
    capture = _life(root, clock)
    protocol = P.parse(WAITS, "long-wait.toml", mode="live")
    assert protocol.learn is True                       # learned from unless it says otherwise
    with Serving(_app(capture)) as api:
        client = ResearchClient(f"http://127.0.0.1:{api.port}", research_token(root))
        target = LiveTarget(client, log=lambda *_: None, poll=0.05)

        def hurt() -> None:                             # the life, feeling it
            deadline = time.monotonic() + 30
            while not capture.record.open_sessions and time.monotonic() < deadline:
                time.sleep(0.02)
            _pain(capture, clock)

        hurting = threading.Thread(target=hurt)
        hurting.start()
        began = time.monotonic()
        outcome = P.run(protocol, target, confirm=P.auto_confirm, log=lambda *_: None)
        hurting.join(30)
        assert time.monotonic() - began < 30            # it did not sit out the minute

        assert outcome.stopped == "welfare" and "STOPPED" in "\n".join(outcome.lines())
        capture.flush()                                 # what the life wrote, on disk to read
        (session,) = list_sessions(root)
        assert session["end_reason"] == "welfare" and session["learn"] is True
        got = list(session_rows(root, session["id"]))
        assert [r["kind"] for r in got if r["kind"] in ("welfare", "session.end")] == ["welfare", "session.end"]
        (fired,) = [r["data"] for r in got if r["kind"] == "welfare"]
        assert fired["rule"] == "pain" and fired["action"] == "end_sessions" and fired["sessions"] == [session["id"]]
        assert not [r for r in rows(root, kinds=["marker"])]          # nothing more was asked of it
        stopped = [r["data"] for r in rows(root, kinds=["protocol.step"]) if r["data"]["do"] == "stopped"]
        assert stopped == [{"protocol": "long-wait@1", "index": 1, "do": "stopped", "reason": "welfare",
                            "session": session["id"]}]

        # The researchers see it: the newest alerts, and the pause.
        alerts = client.alerts()
        assert [a["rule"] for a in alerts["alerts"]] == ["pain"] and alerts["paused"]["rule"] == "pain"

        # No session may begin now: 423 with the reason in words, and a protocol is refused.
        with pytest.raises(ResearchAPIError) as refused:
            client.begin("again", participants=[{"name": "Anna", "role": "researcher"}])
        assert refused.value.status == 423 and "until after its next night" in refused.value.message
        again = LiveTarget(client, log=lambda *_: None, poll=0.05)
        with pytest.raises(ResearchAPIError):
            P.run(protocol, again, confirm=P.auto_confirm, log=lambda *_: None)
        assert len(list_sessions(root)) == 1

        # Its next night's report lifts it: inside its night, by the writer's clock
        # (tests/test_security_welfare_pause.py: a report by day lifts nothing).
        clock.now = _next_night(clock.now)
        capture.night("report", summary="slept; kept nothing", kept=False)
        assert capture.paused is None
        sid = client.begin("the next morning")
        client.end(sid, "done")
    capture.close()
    assert verify(root).ok


def test_the_pause_survives_a_restart_and_the_owner_can_lift_it(tmp_path, capsys):
    from brain.research.__main__ import main

    root, clock = tmp_path / "research", Clock()
    capture = _life(root, clock)
    sid = capture.begin("a visit", participants=[{"name": "Anna", "role": "researcher"}])
    _pain(capture, clock)
    assert sid not in capture.record.open_sessions and capture.paused is not None
    capture.close()

    # The CLI without a life refuses the same way, and so does a restarted life.
    assert main(["--root", str(root), "begin", "--title", "sneaking in"]) == 1
    assert "until after its next night" in capsys.readouterr().out
    with ResearchRecord(root, provenance_of={}) as record, pytest.raises(ResearchPaused):
        record.begin("x")
    assert pause_of(root)["rule"] == "pain"
    capture = _life(root, clock)
    home, auth = _client(_app(capture)), _auth(root)
    refused = home.post("/api/research/sessions", headers=auth, json={"title": "after a restart"})
    assert refused.status_code == 423 and refused.json()["paused"]["rule"] == "pain"
    assert "python -m brain.research resume" in refused.json()["error"]

    # Lifting it early is the owner's: on the life's own machine, with a reason.
    assert home.post("/api/research/resume", headers=auth, json={"reason": "checked"}).status_code == 403
    loopback = _client(_app(capture), host="127.0.0.1")
    assert loopback.post("/api/research/resume", headers=auth, json={}).status_code == 400
    lifted = loopback.post("/api/research/resume", headers=auth,
                           json={"reason": "I sat with it; it is calm", "who": "Owner"})
    assert lifted.status_code == 200 and lifted.json()["kind"] == "welfare.resume"
    assert lifted.json()["data"]["paused_by"] == refused.json()["paused"]["seq"]
    assert loopback.post("/api/research/resume", headers=auth, json={"reason": "again"}).status_code == 409
    begun = home.post("/api/research/sessions", headers=auth, json={"title": "resumed"})
    assert begun.status_code == 200
    capture.end(begun.json()["id"], "done")
    capture.close()

    # And from the command line, with no life running.
    record = ResearchRecord(root, clock=clock, provenance_of={})
    record.event("welfare", {"rule": "distress", "action": "end_sessions", "sessions": ["s-x"],
                             "channel": "valence", "value": -0.8})
    record.close()
    assert main(["--root", str(root), "resume", "--reason", "it slept it off"]) == 0
    assert "resumed" in capsys.readouterr().out
    assert main(["--root", str(root), "resume", "--reason", "twice"]) == 1
    assert pause_of(root) is None and verify(root).ok
    (resumed, again) = [r for r in rows(root, kinds=["welfare.resume"])]
    assert resumed["who"] == "Owner" and again["data"]["reason"] == "it slept it off"


def test_a_participant_who_withdrew_is_refused_and_a_stranger_noted(tmp_path, capsys):
    from brain.research.__main__ import main

    root = tmp_path / "research"
    registry = Registry.at(root)
    registry.add("Anna", "researcher", text_version="2")
    registry.add("Bo", "researcher", text_version="2")
    registry.withdraw("Bo")
    registry.save()
    capture = _life(root)
    home, auth = _client(_app(capture)), _auth(root)
    refused = home.post("/api/research/sessions", headers=auth, json={
        "title": "x", "participants": [{"name": "Anna", "role": "researcher"},
                                       {"name": "R02", "role": "researcher"}]})
    assert refused.status_code == 403 and "R02 withdrew" in refused.json()["error"]
    assert list_sessions(root) == []
    begun = home.post("/api/research/sessions", headers=auth, json={
        "title": "a visit", "participants": [{"name": "Anna", "role": "researcher"},
                                             {"name": "Zed", "role": "guest"}]})
    assert begun.status_code == 200
    sid = begun.json()["id"]
    capture.end(sid, "done")
    capture.close()
    notes = [r["data"]["text"] for r in rows(root, kinds=["note"], session=sid)]
    assert notes == ["Zed is not in the participants registry (participants.json): taking part "
                     "without a pseudonym or a consent record there"]
    assert main(["--root", str(root), "begin", "--title", "y", "--participant", "r02:researcher"]) == 1
    assert "R02 withdrew" in capsys.readouterr().out
    with ResearchRecord(root, provenance_of={}) as record, pytest.raises(ParticipantRefused):
        record.begin("z", participants=[{"name": "R02", "role": "researcher"}])
    assert verify(root).ok


def test_one_who_withdrew_is_refused_by_name_until_they_consent_again(tmp_path, capsys):
    """The soak's finding J: withdrawing re-keys their entry without the name, so their name
    was then taken for a stranger's and admitted with a note. The registry now keeps a salted
    digest of the name, apart from their entry, and a session naming them is refused, saying
    they withdrew; consenting again registers them anew, under a new pseudonym."""
    import json

    from brain.research.__main__ import main
    from brain.research.participants import main as participants

    root = tmp_path / "research"
    common = ["--root", str(root), "--visitors-file", str(tmp_path / "visitors.json")]
    assert participants(common + ["add", "Quinlan", "--role", "researcher", "--consent-version", "2"]) == 0
    registry = Registry.at(root)
    registry.withdraw("Quinlan")
    registry.save()
    text = (root / "participants.json").read_text()
    assert "quinlan" not in text.lower()                                # nowhere in clear
    kept = json.loads(text)
    (digest,) = kept["withdrawn_names"]["names"]
    assert kept["withdrawn_names"]["salt"] and digest not in json.dumps(kept["people"])   # not beside R01
    capsys.readouterr()

    capture = _life(root)
    home, auth = _client(_app(capture)), _auth(root)
    for name in ("Quinlan", " quinlan "):
        refused = home.post("/api/research/sessions", headers=auth, json={
            "title": "x", "participants": [{"name": name, "role": "researcher"}]})
        assert refused.status_code == 403, refused.json()
        assert "withdrew" in refused.json()["error"] and "consenting again" in refused.json()["error"]
    assert home.post("/api/research/sessions", headers=auth, json={
        "title": "x", "participants": [{"name": "Quinlan"}]}).status_code == 403
    assert list_sessions(root) == []
    with pytest.raises(ParticipantRefused, match="withdrew"):
        capture.begin("x", participants=[{"name": "QUINLAN", "role": "guest"}])
    capture.close()
    assert main(["--root", str(root), "begin", "--title", "y", "--participant", "Quinlan:researcher"]) == 1
    assert "Quinlan withdrew" in capsys.readouterr().out
    assert Registry.at(root).allows("Quinlan")[1].startswith("Quinlan withdrew")    # no enrolment either

    # They come back only by consenting again: a new pseudonym, and the name is theirs again.
    assert participants(common + ["add", "Quinlan", "--role", "researcher", "--consent-version", "2"]) == 0
    assert "new registration with a new pseudonym" in capsys.readouterr().out
    registry = Registry.at(root)
    assert registry.find("Quinlan")[1]["pseudonym"] == "R02" and "withdrawn_names" not in registry.data
    with ResearchRecord(root, provenance_of={}) as record:
        sid = record.begin("back again", participants=[{"name": "Quinlan", "role": "researcher"}])
        record.end(sid, "done")
    assert list(rows(root, kinds=["note"], session=sid)) == []          # not a stranger: registered

    # A withdrawal from before digests were kept is refused once the owner names them.
    assert participants(common + ["refuse", "Ola"]) == 0
    assert "Ola" not in (root / "participants.json").read_text()
    with ResearchRecord(root, provenance_of={}) as record, pytest.raises(ParticipantRefused, match="ola withdrew"):
        record.begin("z", participants=[{"name": "ola"}])
    assert participants(common + ["refuse", "Quinlan"]) == 2            # registered: withdraw them instead
    assert verify(root).ok


def test_one_of_the_house_is_not_taken_for_a_registered_person(tmp_path):
    """The record knows people by name: a session that names one of the house by a
    registered person's name, or a visitor by the name of one of the house, is refused
    rather than quietly taking one for the other; and a withdrawn name given to one of the
    house is refused until they are registered as such."""
    root = tmp_path / "research"
    registry = Registry.at(root)
    registry.add("Nora", "researcher", text_version="2")
    registry.add("Marit", "household")
    registry.add("Sam", "guest", text_version="2")
    registry.add("Quinlan", "researcher", text_version="2")
    registry.withdraw("Quinlan")
    registry.save()
    with ResearchRecord(root, provenance_of={}) as record:
        with pytest.raises(ParticipantRefused, match="as a researcher"):
            record.begin("x", participants=[{"name": "Nora", "role": "household"}])
        with pytest.raises(ParticipantRefused, match="one of the house"):
            record.begin("x", participants=[{"name": "marit", "role": "researcher"}])
        with pytest.raises(ParticipantRefused, match="register them as such"):
            record.begin("x", participants=[{"name": "Quinlan", "role": "household"}])
        # As the registry has them, or with no role, they take part; the visit client
        # gives "researcher" to whoever visits, so a guest is not refused for it.
        for people in ([{"name": "Nora", "role": "researcher"}, {"name": "Marit", "role": "household"}],
                       [{"name": "Nora"}, {"name": "Marit"}], [{"name": "Sam", "role": "researcher"}]):
            record.end(record.begin("visit", participants=people), "done")
    registry = Registry.at(root)
    registry.add("Quinlan", "household")                                # one of the house, so called
    registry.save()
    with ResearchRecord(root, provenance_of={}) as record:
        record.end(record.begin("visit", participants=[{"name": "Quinlan", "role": "household"}]), "done")
        with pytest.raises(ParticipantRefused, match="one of the house"):
            record.begin("x", participants=[{"name": "Quinlan", "role": "researcher"}])


def test_a_person_cannot_end_a_session_with_the_lifes_own_reasons(tmp_path, capsys):
    """``night``, ``timeout`` and ``welfare`` say that no person ended a session (the
    analysis and the page mark it so): a researcher's end gives a reason of their own."""
    from brain.research.__main__ import main

    root = tmp_path / "research"
    capture = _life(root)
    home, auth = _client(_app(capture)), _auth(root)
    sid = home.post("/api/research/sessions", headers=auth, json={"title": "x"}).json()["id"]
    for reason in ("night", " Timeout", "welfare"):
        refused = home.post(f"/api/research/sessions/{sid}/end", headers=auth, json={"reason": reason})
        assert refused.status_code == 400 and "other words" in refused.json()["error"]
    assert home.post(f"/api/research/sessions/{sid}/end", headers=auth,
                     json={"reason": "we stopped for the night"}).status_code == 200
    capture.close()
    assert main(["--root", str(root), "end", "s-x", "--reason", "night"]) == 1
    assert "other words" in capsys.readouterr().out


def test_in_the_life_a_welfare_stop_ends_the_session_and_learning_follows(tmp_path, monkeypatch):
    """The life attaches the welfare rules to its record; a rule that ends a session does it
    from inside the record (never taking the life's lock), and the life's next tick sees
    that what may be learned from has changed."""
    from test_research_capture import _living

    root = tmp_path / "research"
    root.mkdir()
    (root / "welfare.toml").write_text(            # a rule that fires on the second state row
        '[rules.test]\nkind = "below"\nchannel = "agency"\nbelow = 100.0\nclear = 101.0\n'
        'seconds = 0.0\nmin_samples = 2\nend_sessions = true\n')
    living = _living(tmp_path, monkeypatch)
    try:
        assert living.welfare is not None and living.welfare.record is living.research.record
        sid = living.research.begin("quiet", learn=False)
        assert living._learning is False
        for _ in range(4):
            living.tick()
        assert sid not in living.research.record.open_sessions
        assert living._learning is True                 # switched back at the next tick
        assert [a["rule"] for a in living.research.alerts()] == ["test"]
        assert living.research.paused is not None
    finally:
        living.close()
    (info,) = list_sessions(root)
    assert info["end_reason"] == "welfare" and verify(root).ok


# ------------------------------------------------------------------ the owner's defaults
def test_protocols_run_on_a_fork_unless_asked_and_are_learned_from_by_default(monkeypatch, capsys):
    from brain.research import targets

    chosen = []

    class Done:
        stopped = ""

        def lines(self):
            return ["done"]

    monkeypatch.setattr(targets, "fork_target", lambda args, protocol: chosen.append("fork") or "fork")
    monkeypatch.setattr(targets, "live_target", lambda args: chosen.append("live") or "live")
    monkeypatch.setattr(P, "run", lambda protocol, target, confirm=None: Done())
    stranger = str(Path(__file__).resolve().parents[1] / "protocols" / "stranger.toml")
    assert P.main(["run", stranger, "--yes"]) == 0
    assert "on a fork of" in capsys.readouterr().out
    assert P.main(["run", stranger, "--yes", "--fork"]) == 0
    assert P.main(["run", stranger, "--yes", "--live"]) == 0
    assert chosen == ["fork", "fork", "live"]
    assert P.parse(WAITS.replace('description = "', 'learn = false\ndescription = "'), "x").learn is False
    assert P.parse(WAITS, "x").learn is True
    assert P.build_parser().parse_args(["run", "x.toml"]).live is False
