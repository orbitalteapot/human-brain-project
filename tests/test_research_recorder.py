"""The record's writer process (``brain/research/recorder.py``), the life's side of it
(``RemoteRecord``), the daily anchors (``brain/research/anchor.py``), and the accounts and
units that put them under their own accounts (``deploy/``): docs/security-review.md, H1
and M8."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from brain.research import anchor as anchors
from brain.research.capture import Capture, open_capture
from brain.research.record import (ParticipantRefused, ResearchPaused, ResearchRecord, row_hash,
                                   rows, shared_with_group, verify)
from brain.research.recorder import (RecorderProtocolError, RecorderRefused, RecorderUnavailable,
                                     Recorder, RemoteRecord, open_writer, peer_credentials)

REPO = Path(__file__).resolve().parents[1]
ME = os.getuid()
T0 = 1_800_000_000.0                      # 2027-01-15, a fixed clock for both writers


class Clock:
    def __init__(self, start: float = T0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def _socket(tmp_path: Path) -> Path:
    path = tmp_path / "w.sock"
    if len(os.fsencode(str(path))) > 100:                     # a Unix socket's path is short
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    return path


def _writer(tmp_path: Path, life=(ME,), admin=(), **options) -> Recorder:
    options.setdefault("log", lambda text: None)
    return Recorder(tmp_path / "record", _socket(tmp_path), list(life), list(admin), **options).start()


def _remote(tmp_path: Path, **options) -> RemoteRecord:
    return RemoteRecord(_socket(tmp_path), provenance_of={"commit": "test"}, **options)


def _plain(found):
    """Rows as both writers must agree on them: what they say, not their salts, hashes,
    times or the session ids (random) — those become their order of appearance."""
    ids = {}
    out = []
    for row in found:
        if row["kind"] in ("record.open", "day.begin"):
            continue
        session = row.get("session")
        for sid in ([session] if isinstance(session, str) else session or []):
            ids.setdefault(sid, f"S{len(ids)}")
        data = json.loads(json.dumps(row["data"]))
        if "id" in data and data["id"] in ids:
            data["id"] = ids[data["id"]]
        out.append({"kind": row["kind"], "who": row["who"], "tick": row["tick"], "data": data,
                    "session": [ids[s] for s in ([session] if isinstance(session, str) else session or [])]})
    return out


def _script(record) -> dict:
    """Every operation the life uses, in one order; what each returned."""
    out = {"learning": [record.learning()]}
    out["heard"] = record.event("heard", {"text": "hello there", "speaker": "Anna", "media": False},
                                who="Anna", tick=3)
    out["said"] = record.event("said", {"text": "hello Anna", "kind": "reply", "to": "Anna"},
                               who="entity", tick=3)
    record.event("action", {"verb": "look", "target": "Anna", "move": [0.0, 0.0]}, who="entity", tick=4)
    record.event("state", {"valence": 0.1, "arousal": 0.2, "interoception": {"pain": 0.0}}, who="entity", tick=4)
    sid = record.begin("first visit", protocol="greeting@1",
                       participants=[{"name": "Anna", "role": "researcher"}, {"name": "Tobias", "role": "household"}],
                       learn=False, notes="the TV was on", meta={"condition": "a"})
    out["open"] = sorted(info["title"] for info in record.open_sessions.values())
    out["learning"].append(record.learning())
    out["mark"] = record.mark("it turned to look", note="slowly", who="Anna")
    out["note"] = record.note("a note", who="Anna")
    record.event("world", {"text": "the door opened", "kind": "event"}, tick=5)
    out["end"] = record.end(sid, reason="done", who="Anna")
    out["learning"].append(record.learning())
    out["paused"] = record.paused
    try:
        record.end("s-none")
    except KeyError as error:
        out["missing"] = type(error).__name__
    return out


# ------------------------------------------------------------------ the writer and RemoteRecord
def test_the_life_writes_through_the_writer_the_rows_it_would_write_itself(tmp_path):
    with ResearchRecord(tmp_path / "local", clock=Clock()) as local:
        here = _script(local)
    writer = _writer(tmp_path, clock=Clock())
    try:
        with _remote(tmp_path) as remote:
            there = _script(remote)
            assert remote.record_root == (tmp_path / "record").resolve()
            assert remote.role == "life" and remote.welfare is True
            remote.flush()
            head = json.loads((tmp_path / "record" / "head.json").read_text())
            assert head["seq"] == remote.seq - 1 and head["hash"] == remote.prev
    finally:
        writer.stop()

    assert verify(tmp_path / "local").ok and verify(tmp_path / "record").ok
    assert _plain(rows(tmp_path / "record")) == _plain(rows(tmp_path / "local"))
    assert here["learning"] == there["learning"] == [True, False, True]
    assert here["open"] == there["open"] == ["first visit"]
    assert here["missing"] == there["missing"] == "KeyError"
    assert here["paused"] is None and there["paused"] is None
    # What the writer answers is the row as written, without its salts; the writer's rows
    # also keep the id of the request each answered (outside the hash: never a row twice).
    for name in ("heard", "said", "mark", "note"):
        assert "salt" not in there[name] and "salt" in here[name]
        assert "request" not in here[name] and re.fullmatch(r"[0-9a-f]{32}", there[name]["request"])
        assert {k: v for k, v in here[name].items() if k not in ("salt", "hash", "prev", "seq", "t", "session")} == \
               {k: v for k, v in there[name].items() if k not in ("hash", "prev", "seq", "t", "session", "request")}
    assert there["end"]["end_reason"] == "done" and there["end"]["participants"][0]["name"] == "Anna"
    # The connection is named in the record: its pid and uid from the socket itself.
    opened = [r["data"] for r in rows(tmp_path / "record", kinds=["record.open"])]
    connection = [d for d in opened if d.get("via") == "recorder"]
    assert connection and connection[0]["uid"] == ME and connection[0]["pid"] == os.getpid()
    assert connection[0]["provenance"] == {"commit": "test"} and connection[0]["role"] == "life"


def test_rows_the_writer_wrote_for_a_request_reach_the_lifes_listeners(tmp_path):
    writer = _writer(tmp_path)
    try:
        with _remote(tmp_path) as remote:
            seen = []
            remote.listeners.append(seen.append)
            sid = remote.begin("visit", participants=[{"name": "Nobody-in-registry", "role": "guest"}])
            assert [r["kind"] for r in seen] == ["record.open", "session.begin"]
            remote.end(sid)
            assert seen[-1]["kind"] == "session.end" and all("salt" not in r for r in seen)

            def broken(row):
                raise RuntimeError("boom")
            remote.listeners.append(broken)
            remote.note("x")
            assert broken not in remote.listeners
    finally:
        writer.stop()
    notes = [r["data"]["text"] for r in rows(tmp_path / "record", kinds=["note"])]
    assert any("listener broken dropped" in text for text in notes)


def test_the_writer_keeps_its_own_rows_and_the_owners_operations(tmp_path):
    writer = _writer(tmp_path)
    try:
        with _remote(tmp_path) as remote:
            for kind in ("welfare", "welfare.resume", "record.open", "day.begin", "session.begin",
                         "session.end", "forget"):
                with pytest.raises(RecorderRefused, match="writer's own"):
                    remote.event(kind, {"x": 1})
            with pytest.raises(ValueError, match="time"):
                remote.event("note", {"text": "backdated"}, t=1.0)
            with pytest.raises(RecorderRefused, match="owner"):
                remote.call("resume", reason="I am fine")
            with pytest.raises(RecorderRefused):
                remote.rewrite_rows(lambda row: False)
            with pytest.raises(ValueError):
                remote.call("event", kind="note", data="not an object")
            with pytest.raises(RecorderProtocolError):
                remote.call("no-such-operation")
            remote.note("still writing")                     # the connection survived each refusal
    finally:
        writer.stop()
    kinds = [r["kind"] for r in rows(tmp_path / "record")]
    assert "welfare" not in kinds and "forget" not in kinds and kinds.count("note") == 1


def test_the_writer_refuses_any_account_but_the_lifes_and_the_owners(tmp_path):
    # SO_PEERCRED: the kernel says who is at the other end.
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert peer_credentials(left)[1:] == (ME, os.getgid())
    finally:
        left.close()
        right.close()

    logged = []
    writer = _writer(tmp_path, life=(ME + 12345,), admin=(ME + 54321,), log=logged.append)
    try:
        with pytest.raises(RecorderRefused, match=f"uid {ME} may not write"):
            _remote(tmp_path)
        assert writer.refused == 1 and any(f"refused uid {ME}" in line for line in logged)
    finally:
        writer.stop()
    assert [r["kind"] for r in rows(tmp_path / "record")] == ["day.begin", "record.open"]


def test_roles_come_from_the_peers_account(tmp_path):
    accounts = []                         # the uid each new connection is said to have
    writer = _writer(tmp_path, life=(5001,), admin=(5002,), max_clients=1,
                     credentials=lambda conn: (4242, accounts.pop(0), 4242))
    try:
        accounts.append(5001)
        life = _remote(tmp_path)
        accounts.append(5001)
        with pytest.raises(RecorderRefused, match="at once"):     # the life's places are full...
            _remote(tmp_path)
        accounts.append(5002)
        owner = _remote(tmp_path)                                  # ...the owner's are its own
        accounts.append(5003)
        with pytest.raises(RecorderRefused):
            _remote(tmp_path)
        assert life.role == "life" and owner.role == "admin"
        assert life.hello["allowed"] == {"life": [5001], "admin": [5002]}
        owner.note("the owner's note")
        assert owner.resume("nothing paused") is None
        life.close()
        owner.close()
    finally:
        writer.stop()


def test_welfare_runs_in_the_writer_ends_sessions_and_holds_the_pause(tmp_path):
    clock = Clock()
    accounts = []
    writer = _writer(tmp_path, life=(5001,), admin=(5002,), clock=clock,
                     credentials=lambda conn: (4242, accounts.pop(0), 4242))
    try:
        accounts.append(5001)
        life = _remote(tmp_path)
        capture = Capture(life, log=lambda text: None)
        assert capture.remote and capture.watch_welfare() is None      # the writer watches
        seen = []
        life.listeners.append(seen.append)
        sid = capture.begin("a hard session", participants=[{"name": "Anna", "role": "researcher"}],
                            learn=False)
        assert capture.learning() is False
        for _ in range(9):                                # pain 0.9 for 40 s of record time
            capture.state({"interoception": {"pain": 0.9}, "valence": 0.0, "arousal": 0.1})
            clock.now += 5.0
        # The writer's rule fired on the life's own state row; the reply told the life.
        assert sid not in life.open_sessions and capture.learning() is True
        assert any(r["kind"] == "welfare" and r["data"]["action"] == "end_sessions" for r in seen)
        assert any(r["kind"] == "session.end" and r["data"]["reason"] == "welfare" for r in seen)
        assert capture.paused is not None and capture.paused["rule"] == "pain"
        assert capture.alerts(5)[-1]["rule"] == "pain"
        assert json.loads((tmp_path / "record" / "alerts.jsonl").read_text().splitlines()[-1])["rule"] == "pain"
        with pytest.raises(ResearchPaused):
            capture.begin("again")
        # The life cannot lift it; the owner can, at the writer.
        with pytest.raises(ResearchPaused, match="the owner does, at the record's writer"):
            capture.resume("I feel fine")
        accounts.append(5002)
        with _remote(tmp_path) as owner:
            row = owner.resume("I checked on it; it is well", who="Owner")
            assert row["kind"] == "welfare.resume"
        capture.note("after")                             # the life's view catches up on its next row
        assert capture.paused is None
        capture.end(capture.begin("calm again"))
        life.close()
    finally:
        writer.stop()
    assert verify(tmp_path / "record").ok


def test_a_withdrawn_participant_is_refused_by_the_writer(tmp_path):
    from brain.research.participants import Registry

    registry = Registry.at(tmp_path / "record")
    registry.add("Anna", "researcher", text_version="1")
    registry.withdraw("Anna")
    registry.save()
    writer = _writer(tmp_path)
    try:
        with _remote(tmp_path) as remote:
            with pytest.raises(ParticipantRefused, match="R01 withdrew"):
                remote.begin("visit", participants=[{"name": "R01", "role": "researcher"}])
            assert remote.open_sessions == {}
    finally:
        writer.stop()


def _until(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)


def test_forgetting_is_the_owners_and_runs_in_the_writer(tmp_path):
    """The record pass through the writer, as the owner (``governance.withdraw_split`` does
    this between the life pass's steps; tests/test_research_governance.py runs it all)."""
    from brain.research import governance as gov
    from brain.research.participants import Registry, issue_join_token

    root = tmp_path / "record"
    registry = Registry.at(root)
    registry.add("Anna", "researcher", text_version="1")
    issue_join_token(registry, "Anna", root)
    registry.save()
    with ResearchRecord(root, clock=Clock(), provenance_of={}) as record:
        record.event("heard", {"text": "my sister lives in Tromsø by the harbour", "speaker": "Anna"}, who="Anna")
        record.event("said", {"text": "hello Anna, how is your sister in Tromsø", "to": "Anna"}, who="entity")
    accounts = []
    writer = _writer(tmp_path, life=(5001,), admin=(5002,), credentials=lambda conn: (4242, accounts.pop(0), 4242))
    try:
        accounts.append(5001)
        life = _remote(tmp_path)
        with pytest.raises(RecorderRefused, match="forget is the owner's"):
            life.call("forget", step="plan", who="Anna")
        accounts.append(5002)
        owner = _remote(tmp_path)
        # While the life's account is connected, nothing is done; counting is allowed.
        with pytest.raises(gov.LifeIsRunning, match="1 connection"):
            owner.call("forget", step="plan", who="R01")
        counted = gov.Plan.from_dict(owner.call("forget", step="plan", who="R01", dry_run=True))
        assert counted.key == "Anna" and counted.said == ["my sister lives in Tromsø by the harbour"]
        life.note("Anna waved")                                   # no hold for a count
        life.close()
        _until(lambda: not writer.life_connections())

        plan = gov.Plan.from_dict(owner.call("forget", step="plan", who="R01", date="2027-01-16"))
        assert plan.pseudonym == "R01" and plan.registered
        # From the plan on, a row naming her is refused, whoever asks; others are written.
        accounts.append(5001)
        with _remote(tmp_path) as again:
            with pytest.raises(RecorderRefused, match="R01 is being forgotten"):
                again.note("Anna is back")
            with pytest.raises(RecorderRefused, match="being forgotten"):
                again.begin("visit", participants=[{"name": "anna", "role": "researcher"}])
            again.note("the kettle boiled")
        _until(lambda: not writer.life_connections())
        with pytest.raises(RecorderRefused, match="being forgotten"):
            owner.event("heard", {"text": "hi", "speaker": "Anna"}, who="Anna")
        result = gov.PassResult.from_dict(owner.call("forget", step="record", plan=plan.as_dict(), life=None))
        assert result.status == "done" and result.residue == [] and result.checks["chain"].startswith("ok")
        assert result.stores["record"]["rows_erased"] == 1 and result.stores["registry"] == {
            "withdrawn": 1, "join_tokens": 1}
        owner.note("Anna's desk is free now")                     # the hold ended with the pass
        with pytest.raises(gov.AlreadyWithdrawn, match="R01 withdrew on 2027-01-16"):
            owner.call("forget", step="plan", who="R01")
        owner.close()
    finally:
        writer.stop()
    found = list(rows(root))
    (forget,) = [r for r in found if r["kind"] == "forget"]
    assert forget["data"]["passes"] == {"life": "not run", "record": "done"} and forget["data"]["rows"] == 1
    said = next(r for r in found if r["kind"] == "said")
    assert said["data"]["text"] == "[forgotten]" and said["redacted"]["text"] == "hello [forgotten], how is your sister in Tromsø"
    assert verify(root).ok and gov.verify_redactions(root).ok
    assert not (root / "join" / "R01.token").exists() and "[forgotten] R01" in Registry.at(root).people
    notes = [r for r in found if r["kind"] == "note"]
    assert [r["data"]["text"] for r in notes] == ["[forgotten]", "the kettle boiled", "Anna's desk is free now"]
    assert notes[0]["redacted"] == {"text": "[forgotten] waved"}       # written before: forgotten too


def test_the_owners_hold_lapses_and_can_be_released(tmp_path):
    from brain.research.participants import Registry

    registry = Registry.at(tmp_path / "record")
    registry.add("Anna", "researcher", text_version="1")
    registry.save()
    writer = _writer(tmp_path, life=(ME + 1,), admin=(ME,))
    try:
        with _remote(tmp_path) as owner:
            owner.call("forget", step="plan", who="Anna")
            with pytest.raises(RecorderRefused):
                owner.note("Anna again")
            owner.call("forget", step="release")
            owner.note("Anna again")
            writer.forget_hold = 0.0
            owner.call("forget", step="plan", who="Anna")
            owner.note("Anna once more")                          # lapsed at once
            with pytest.raises(ValueError, match="step"):
                owner.call("forget", step="nothing")
            with pytest.raises(ValueError, match="a plan"):
                owner.call("forget", step="record", plan={"key": "Anna"})
            # The owner's requests may be large (a plan carries all they said); the life's may not.
            big = "word " * 300_000
            with pytest.raises(ValueError):
                owner.call("forget", step="plan", who="Anna", also=[big], role="nobody")
    finally:
        writer.stop()


def _raw(path: Path) -> socket.socket:
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(5.0)
    conn.connect(str(path))
    return conn


def _read_reply(conn: socket.socket):
    header = b""
    while len(header) < 4:
        chunk = conn.recv(4 - len(header))
        if not chunk:
            return None
        header += chunk
    size = struct.unpack(">I", header)[0]
    body = b""
    while len(body) < size:
        body += conn.recv(size - len(body))
    return json.loads(body)


def test_messages_are_bounded_and_a_slow_client_blocks_nobody(tmp_path):
    writer = _writer(tmp_path, io_seconds=2.0, max_request=4096, max_clients=3)
    try:
        # Too large: refused before the body is read, and closed.
        big = _raw(_socket(tmp_path))
        big.sendall(struct.pack(">I", 1 << 20))
        reply = _read_reply(big)
        assert reply["ok"] is False and reply["error"]["type"] == "Protocol" and "over the limit" in reply["error"]["message"]
        assert big.recv(1) == b""
        big.close()
        # Half a header, then nothing: closed after io_seconds; meanwhile others are served.
        slow = _raw(_socket(tmp_path))
        slow.sendall(b"\x00\x00")
        stalled = time.monotonic()
        with _remote(tmp_path) as remote:
            remote.note("written while a client stalls")
            assert time.monotonic() - stalled < 1.5                 # before the stalled one timed out
            slow.settimeout(15.0)
            assert slow.recv(1) == b""                              # the writer gave up on it
            assert time.monotonic() - stalled >= 1.9
            deadline = time.monotonic() + 10.0
            while len(writer._clients) > 1 and time.monotonic() < deadline:
                time.sleep(0.02)
            # A reply larger than the client takes is refused, not read into memory.
            with pytest.raises(RecorderProtocolError, match="over the limit"):
                RemoteRecord(_socket(tmp_path), provenance_of={}, max_reply=64)
            # More connections than it serves: refused, and the record goes on.
            held = [_remote(tmp_path), _remote(tmp_path)]
            with pytest.raises(RecorderRefused, match="connections of this account at once"):
                _remote(tmp_path)
            for other in held:
                other.close()
            remote.note("and after")
        slow.close()
        # Not JSON: an error, then closed.
        junk = _raw(_socket(tmp_path))
        junk.sendall(struct.pack(">I", 3) + b"\xff\xfe!")
        assert _read_reply(junk)["error"]["type"] == "Protocol"
        junk.close()
    finally:
        writer.stop()
    assert [r["data"]["text"] for r in rows(tmp_path / "record", kinds=["note"])] == [
        "written while a client stalls", "and after"]


def test_a_dead_writer_fails_the_request_and_the_next_one_connects_again(tmp_path):
    writer = _writer(tmp_path)
    remote = _remote(tmp_path)
    remote.note("one")
    writer.stop()
    with pytest.raises(RecorderUnavailable):
        remote.note("lost: the writer is gone")
    writer = _writer(tmp_path)
    try:
        remote.note("two")                                # connected again, hello and all
        remote.close()
    finally:
        writer.stop()
    texts = [r["data"]["text"] for r in rows(tmp_path / "record", kinds=["note"])]
    assert texts == ["one", "two"] and verify(tmp_path / "record").ok
    with pytest.raises(RecorderUnavailable):
        RemoteRecord(tmp_path / "nobody.sock", provenance_of={})


def test_a_row_sent_after_the_writer_closed_an_idle_connection_is_written_once(tmp_path):
    """The writer closes a connection idle for IDLE_SECONDS. The next row on it was lost:
    the client found the connection closed as it sent, and dropped the request. Now it
    connects again and sends it, once: nothing of it had reached the writer."""
    writer = _writer(tmp_path, idle_seconds=0.3)
    try:
        remote = _remote(tmp_path)
        remote.note("the day")
        _until(lambda: not writer._clients)                  # an idle hour, shortened
        assert not writer._clients
        row = remote.event("night", {"phase": "begin", "held_back": {}}, who="entity")
        assert row["kind"] == "night" and row["data"]["phase"] == "begin"
        assert len(row["request"]) == 32                     # the id the writer checks, in the row
        _until(lambda: not writer._clients)                  # and once more, for a note
        assert remote.note("the morning")["data"]["text"] == "the morning"
        remote.close()
    finally:
        writer.stop()
    found = list(rows(tmp_path / "record"))
    assert [r["data"]["phase"] for r in found if r["kind"] == "night"] == ["begin"]
    assert [r["data"]["text"] for r in found if r["kind"] == "note"] == ["the day", "the morning"]
    assert sum(r["kind"] == "record.open" and r["data"].get("via") == "recorder" for r in found) == 3
    assert verify(tmp_path / "record").ok


def _answer_lost(monkeypatch, kind: str, then=None):
    """The writer writes the first row of ``kind`` and dies before the answer to that
    request leaves (``then`` runs first: a writer started again, say). Returns the rows
    whose answers were lost."""
    from brain.research import recorder

    real = recorder.send_message
    lost = []

    def send(conn, message, timeout=recorder.IO_SECONDS):
        written = [r for r in (message.get("rows") or []) if r.get("kind") == kind] \
            if isinstance(message, dict) and "ok" in message else []
        if written and not lost:
            lost.extend(written)
            if then is not None:
                then()
            raise BrokenPipeError(32, "the writer died before it answered")
        return real(conn, message, timeout=timeout)

    monkeypatch.setattr(recorder, "send_message", send)
    return lost


def test_a_writer_that_dies_mid_request_does_not_write_the_row_twice(tmp_path, monkeypatch):
    """The row was written and the answer never came: the client cannot know whether it
    was written. The request carries an id the writer checks; sent again, it is answered
    with the row already written, and the chain has it once."""
    writer = _writer(tmp_path)
    try:
        lost = _answer_lost(monkeypatch, "night")
        remote = _remote(tmp_path)
        said = []
        remote.listeners.append(said.append)
        row = remote.event("night", {"phase": "report", "summary": "slept"}, who="entity")
        assert lost and row["seq"] == lost[0]["seq"] and row["request"] == lost[0]["request"]
        assert [r["seq"] for r in said if r["kind"] == "night"] == [row["seq"]]
        # A request without an id is not sent again when its answer is lost: it raises, and
        # says that it may have been carried out.
        lost = _answer_lost(monkeypatch, "session.begin")
        with pytest.raises(RecorderUnavailable, match="may or may not have been carried out"):
            remote.begin("a visit")
        assert lost and remote.note("after")["data"]["text"] == "after"
        remote.close()
    finally:
        writer.stop()
    found = list(rows(tmp_path / "record"))
    assert [r["data"]["phase"] for r in found if r["kind"] == "night"] == ["report"]
    assert sum(r["kind"] == "session.begin" for r in found) == 1
    assert verify(tmp_path / "record").ok


def test_a_writer_that_dies_and_starts_again_still_does_not_write_the_row_twice(tmp_path, monkeypatch):
    """The writer's process ends after the row reached its file and before the answer left,
    and its service starts it again: the new writer reads the ids back from the end of the
    record, and the request sent again is answered with that row."""
    writers = [_writer(tmp_path)]

    def die_and_start_again():
        old = writers[-1]
        old.interrupt()                                  # it stops accepting ...
        old._server.close()
        with old.record._lock:
            old.record.close()                           # ... its rows are in the file ...
        old.socket_path.unlink()
        old._stopped = True                              # ... and it is gone
        writers.append(_writer(tmp_path))                # started again, as its unit would

    lost = _answer_lost(monkeypatch, "night", then=die_and_start_again)
    try:
        remote = _remote(tmp_path)
        row = remote.event("night", {"phase": "report", "summary": "slept"}, who="entity")
        assert lost and len(writers) == 2
        assert row["seq"] == lost[0]["seq"] and row["hash"] == lost[0]["hash"]
        assert remote.note("after the restart")["data"]["text"] == "after the restart"
        remote.close()
    finally:
        writers[-1].stop()
    found = list(rows(tmp_path / "record"))
    assert [r["data"]["phase"] for r in found if r["kind"] == "night"] == ["report"]
    assert verify(tmp_path / "record").ok


def test_the_writer_checks_the_request_ids_it_is_given(tmp_path):
    writer = _writer(tmp_path)
    try:
        conn = _raw(_socket(tmp_path))

        def ask(**request):
            body = json.dumps(request).encode()
            conn.sendall(struct.pack(">I", len(body)) + body)
            return _read_reply(conn)

        assert ask(op="hello", provenance={})["ok"]
        bad = ask(op="note", text="x", request="not an id")
        assert bad["ok"] is False and bad["error"]["type"] == "ValueError"
        first = ask(op="note", text="once", request="a" * 32)
        again = ask(op="note", text="once", request="a" * 32)
        assert first["ok"] and again["ok"] and again.get("again") is True
        assert again["result"]["seq"] == first["result"]["seq"] and again["rows"] == first["rows"]
        other = ask(op="note", text="once", request="b" * 32)        # another request: another row
        assert other["result"]["seq"] == first["result"]["seq"] + 1
        conn.close()
    finally:
        writer.stop()
    assert [r["data"]["text"] for r in rows(tmp_path / "record", kinds=["note"])] == ["once", "once"]
    assert verify(tmp_path / "record").ok


def test_open_writer_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("HBP_RECORD_SOCKET", raising=False)
    with open_writer(tmp_path / "direct") as record:
        assert isinstance(record, ResearchRecord)
    writer = _writer(tmp_path)
    try:
        monkeypatch.setenv("HBP_RECORD_SOCKET", str(_socket(tmp_path)))
        with open_writer(tmp_path / "ignored") as record:
            assert isinstance(record, RemoteRecord)
            record.note("through the writer")
        # The rigour tools' writer and the researcher's command line go the same way.
        from brain.research._rigour import RowWriter
        from brain.research.client import add_commands, run_command

        row = RowWriter(tmp_path / "ignored").write("coding", {"action": "judge", "scheme": "s", "segment": "x",
                                                               "codes": {"a": 1}}, who="R01")
        assert row["kind"] == "coding" and "salt" not in row
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--root", type=Path, default=tmp_path / "ignored")
        add_commands(parser.add_subparsers(dest="command"))
        assert run_command(parser.parse_args(["mark", "it looked"])) == 0
    finally:
        writer.stop()
    kinds = [r["kind"] for r in rows(tmp_path / "record")]
    assert {"note", "coding", "marker"} <= set(kinds)
    assert not (tmp_path / "ignored").exists()


# ------------------------------------------------------------------ the life over the socket
def test_a_life_records_through_the_writer(tmp_path, monkeypatch):
    from test_research_capture import LIVING_KINDS, _living

    writer = _writer(tmp_path, admin=(ME,))
    try:
        living = _living(tmp_path, monkeypatch, research_socket=str(_socket(tmp_path)))
        assert living.research.remote and living.welfare is None
        living.run(ticks=12)
        # The research API works over a remote record: the sessions come from the writer.
        from fastapi.testclient import TestClient

        from brain.interface.server import create_app
        from brain.research.capture import research_token

        token = research_token(tmp_path / "research")
        auth = {"Authorization": f"Bearer {token}"}
        app = TestClient(create_app(research=living.research), client=("127.0.0.1", 50000))
        began = app.post("/api/research/sessions", json={"title": "visit", "learn": False}, headers=auth)
        assert began.status_code == 200, began.text
        sid = began.json()["id"]
        assert [s["id"] for s in app.get("/api/research/sessions", headers=auth).json()] == [sid]
        assert app.get("/api/research/head", headers=auth).json()["seq"] >= 0
        living.run(ticks=3)                       # learning off follows the writer's view
        assert living._learning is False
        assert app.post(f"/api/research/sessions/{sid}/end", json={"reason": "done"}, headers=auth).status_code == 200
        assert app.get("/api/research/alerts", headers=auth).json() == {"alerts": [], "paused": None}
        assert app.post("/api/research/resume", json={"reason": "x"}, headers=auth).status_code == 409
        living.save()
        living.close()
    finally:
        writer.stop()
    root = tmp_path / "record"
    assert verify(root).ok
    kinds = {r["kind"] for r in rows(root)}
    assert LIVING_KINDS <= kinds and {"session.begin", "session.end"} <= kinds
    # The life's own research folder keeps the API's token, and nothing of the record.
    assert sorted(p.name for p in (tmp_path / "research").iterdir()) == [".token"]
    assert stat.S_IMODE((tmp_path / "research" / ".token").stat().st_mode) == 0o600


def test_a_life_refuses_to_start_without_its_writer_or_its_welfare(tmp_path, monkeypatch):
    from test_research_capture import _living

    with pytest.raises(SystemExit, match="did not answer"):
        _living(tmp_path, monkeypatch, research_socket=str(_socket(tmp_path)))
    writer = _writer(tmp_path, welfare=False)
    try:
        with pytest.raises(SystemExit, match="watches no welfare rules"):
            _living(tmp_path, monkeypatch, research_socket=str(_socket(tmp_path)))
        # A conversation (talk.py: no welfare) may record there all the same.
        capture = open_capture(tmp_path / "talk", token=False, socket=str(_socket(tmp_path)))
        capture.words("hello", speaker="Owner")
        capture.close()
    finally:
        writer.stop()


# ------------------------------------------------------------------ group-readable record
def test_a_record_shared_with_its_readers_group_is_group_readable(tmp_path):
    root = tmp_path / "shared"
    root.mkdir()
    os.chmod(root, 0o2750)
    assert shared_with_group(root)
    with ResearchRecord(root) as record:
        record.begin("visit")
        record.note("hello")
    for folder in (root, root / "days", root / "sessions"):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o2750, folder
    from brain.research.participants import Registry

    registry = Registry.at(root)
    registry.add("Anna", "researcher", text_version="1")
    registry.save()
    for path in [*root.glob("days/*.jsonl"), *root.glob("sessions/*.json"), root / "head.json", root / ".writer",
                 root / "participants.json"]:
        assert stat.S_IMODE(path.stat().st_mode) == 0o640, path
    # Unshared, as before: owner-only.
    with ResearchRecord(tmp_path / "private") as record:
        record.note("x")
    assert stat.S_IMODE((tmp_path / "private" / "days").stat().st_mode) == 0o700
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in (tmp_path / "private" / "days").iterdir())


# ------------------------------------------------------------------ anchors
def _record(root: Path, clock: Clock, notes: int = 5) -> None:
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        for i in range(notes):
            record.note(f"note {i}", who="Anna")
            clock.now += 3600.0


def _rewrite(root: Path, seq: int) -> None:
    """What someone who can write the folder can do: change a row and recompute every
    hash after it. ``verify`` alone then finds nothing."""
    prev = None
    for path in sorted((root / "days").glob("*.jsonl")):
        out = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["seq"] == seq:
                row["data"]["text"] = "something else"
            if prev is not None:
                row["prev"] = prev
            if row["seq"] >= seq:
                row["hash"] = row_hash(row)
            prev = row["hash"]
            out.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        path.write_text("\n".join(out) + "\n")


def _ssh_through_the_forced_command(log: Path):
    """``ssh`` as the other machine runs it: the key's only command, deploy/anchor-append.sh,
    with what was asked in SSH_ORIGINAL_COMMAND."""
    script = REPO / "deploy" / "anchor-append.sh"

    def run(command, input=None, capture_output=True, text=True, timeout=None):
        env = {**os.environ, "SSH_ORIGINAL_COMMAND": command[-1], "HBP_ANCHOR_LOG": str(log)}
        return subprocess.run(["sh", str(script)], input=input, capture_output=True, text=True,
                              timeout=timeout, env=env)
    return run


def test_anchors_are_pushed_checked_and_a_rewrite_since_is_caught(tmp_path):
    if not shutil.which("flock"):
        pytest.skip("flock (util-linux) is needed by the forced command")
    clock = Clock()
    root = tmp_path / "record"
    _record(root, clock, 5)
    other = tmp_path / "other-machine"
    remote_log = tmp_path / "nas" / "anchors.jsonl"
    remote_log.parent.mkdir()
    targets = [anchors.Folder(other), anchors.SSH("hbp-anchor@nas", run=_ssh_through_the_forced_command(remote_log))]
    local = root / "anchors.jsonl"

    status, said = anchors.push(root, local, targets, clock=clock)
    assert status == 0, said
    first = json.loads(local.read_text())
    assert set(first) == {"seq", "hash", "t", "day"} and anchors.LINE.match(local.read_text().strip())
    assert (other / "anchors.jsonl").read_text() == local.read_text() == remote_log.read_text()
    _record(root, clock, 4)                                            # another day of life
    clock.now += 86400.0
    assert anchors.push(root, local, targets, clock=clock)[0] == 0
    assert len(local.read_text().splitlines()) == 2
    status, said = anchors.check(root, local, targets, now=clock.now)
    assert status == 0 and any("intact" in line and "2 anchors" in line for line in said), said
    known = anchors.parse(local.read_text())[0]
    assert verify(root, anchors=known).ok
    assert verify(root, anchors=[a["hash"] for a in known]).ok

    # Someone rewrites row 3 and every hash after it: verify alone finds nothing...
    _rewrite(root, 3)
    assert verify(root).ok
    # ...the anchors do, and say between which rows history changed.
    status, said = anchors.check(root, local, targets, now=clock.now)
    assert status == 2
    text = "\n".join(said)
    assert "REWRITTEN" in text and f"row {known[0]['seq']}" in text, text
    assert "2 of 2 anchors no longer hold" in text
    assert not verify(root, anchors=known).ok and "rewritten since" in verify(root, anchors=known).problem
    # A push refuses to vouch for the rewritten record.
    status, said = anchors.push(root, local, targets, clock=clock)
    assert status == 2 and "Not anchored" in said[-1]
    assert len(remote_log.read_text().splitlines()) == 2


def test_a_rewrite_after_the_last_anchor_leaves_the_earlier_ones_holding(tmp_path):
    clock = Clock()
    root = tmp_path / "record"
    _record(root, clock, 3)
    other = anchors.Folder(tmp_path / "other")
    assert anchors.push(root, None, [other], clock=clock)[0] == 0
    _record(root, clock, 3)
    assert anchors.push(root, None, [other], clock=clock)[0] == 0
    seqs = [a["seq"] for a in anchors.parse(other.read())[0]]
    _rewrite(root, seqs[0] + 1)                     # after the first anchor, before the second
    finding = anchors.check_anchors(root, anchors.parse(other.read())[0])
    assert not finding.ok
    assert f"between rows {seqs[0]} and {seqs[1]}" in finding.describe(), finding.describe()


def test_anchors_say_when_the_local_copy_and_the_other_machine_disagree(tmp_path):
    clock = Clock()
    root = tmp_path / "record"
    _record(root, clock, 2)
    other = anchors.Folder(tmp_path / "other")
    local = tmp_path / "local.jsonl"
    for _ in range(2):
        assert anchors.push(root, local, [other], clock=clock)[0] == 0
        clock.now += 3600
    local.write_text(local.read_text().splitlines()[0] + "\nnot an anchor\n")
    status, said = anchors.check(root, local, [other], now=clock.now)
    text = "\n".join(said)
    assert "the local copy lacks 1 anchor" in text and "line 2 is not an anchor" in text
    assert status == 0                               # the record itself still holds
    # Old anchors: the check says so.
    status, said = anchors.check(root, local, [other], now=clock.now + 30 * 3600)
    assert status == 1 and any("older than 26" in line for line in said)


def test_the_newest_row_skips_a_line_being_written(tmp_path):
    clock = Clock()
    root = tmp_path / "record"
    _record(root, clock, 3)
    newest = anchors.newest_row(root)
    day = sorted((root / "days").glob("*.jsonl"))[-1]
    with day.open("a") as handle:
        handle.write('{"seq": 99, "half')
    assert anchors.newest_row(root)["hash"] == newest["hash"]
    assert anchors.main(["push", "--root", str(root)]) == 1           # nowhere to push: refused


# ------------------------------------------------------------------ accounts and units
def test_the_accounts_script_is_sound_and_says_what_it_would_do(tmp_path):
    script = REPO / "deploy" / "accounts.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    assert subprocess.run(["sh", "-n", str(REPO / "deploy" / "anchor-append.sh")]).returncode == 0
    if shutil.which("shellcheck"):
        done = subprocess.run(["shellcheck", "-S", "warning", str(script), str(REPO / "deploy" / "anchor-append.sh")],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stdout
    where = tmp_path / "hbp"
    done = subprocess.run(["bash", str(script), "--owner", "someone", "--dir", str(where), "--dry-run",
                           "--install-units"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert not where.exists()                                         # a dry run changes nothing
    for expected in ("groupadd --system hbp-research",
                     "useradd --system --user-group --home-dir " + str(where / "life"),
                     "useradd --system --gid hbp-research --home-dir " + str(where / "record"),
                     "usermod -a -G hbp-research someone",
                     f"install -d -o hbp-record -g hbp-research -m 2750 {where / 'research'}",
                     # Its home is root's; its clone of the code the self-change gate's account's.
                     f"install -d -o root -g hbp-life -m 0751 {where / 'life'}",
                     "useradd --system --user-group --home-dir /var/lib/hbp-selfchange",
                     f"install -d -o hbp-selfchange -g hbp-selfchange -m 0755 {where / 'life' / 'human-brain-project'}",
                     "runuser -u hbp-selfchange -- env HOME=/var/lib/hbp-selfchange sh -c umask 022; exec git clone",
                     f"install -d -o hbp-life -g hbp-life -m 0700 {where / 'life' / 'human-brain-project' / 'checkpoints'}",
                     "install /etc/systemd/system/hbp-selfchange.service",
                     "chown -R -h hbp-record:hbp-research",
                     "(as hbp-record) write " + str(where / "research" / ".token") + ", mode 0640",
                     "(as hbp-life) write " + str(where / "life" / "human-brain-project" / "research" / ".token")
                     + ", mode 0600",
                     "ssh-keygen", "install /etc/systemd/system/hbp-life.service"):
        assert expected in out, expected
    # What is inside the life's own folders is never touched as root: root makes only the folders
    # of its root-owned home and those in the gate's clone, each by its name (never through a link
    # the life could have planted); the clone is written as the gate's account.
    made = {where / "life" / own for own in (".config", ".brain", ".cache", "day-frames", "human-brain-project")} | {
        where / "life" / "human-brain-project" / part
        for part in ("checkpoints", "workspace", "corpora", "research", "experiments")}
    for line in out.splitlines():
        if str(where / "life") + "/" in line and line.startswith("+ ") and "chown -R -h" not in line:
            if line.startswith("+ install -d -o "):
                assert Path(line.split()[-1]) in made, line
            else:
                assert line.startswith(("+ runuser -u hbp-life", "+ (as hbp-life)", "+ runuser -u hbp-selfchange")), line
    for owner in ("root", "hbp-life", ""):
        refused = subprocess.run(["bash", str(script), "--owner", owner, "--dry-run"], capture_output=True,
                                 text=True, env={**os.environ, "SUDO_USER": ""})
        assert refused.returncode == 2


def _unit(path: Path) -> dict:
    out: dict = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "[")) and "=" in line:
            key, value = line.split("=", 1)
            out.setdefault(key, []).append(value)
    return out


def test_the_system_units_confine_each_account(tmp_path):
    folder = REPO / "deploy" / "systemd" / "system"
    services = sorted(folder.glob("*.service"))
    assert {p.stem for p in services} >= {"hbp-life", "hbp-record", "hbp-night", "hbp-research-page",
                                          "hbp-anchor", "hbp-battery", "hbp-coordinator"}
    for path in services:
        unit = _unit(path)
        for key, value in (("NoNewPrivileges", "yes"), ("ProtectSystem", "strict"), ("ProtectHome", "yes"),
                           ("PrivateTmp", "yes")):
            assert unit.get(key) == [value], (path.name, key)
        assert "User" in unit or unit.get("DynamicUser") == ["yes"], path.name
    life = _unit(folder / "hbp-life.service")
    assert life["User"] == ["hbp-life"] and life["ReadWritePaths"][0].split()[0] == "/srv/hbp/life"
    # Its code is the self-change gate's: read-only to every unit of the life's account (its own
    # folders in it excepted), and asked of the gate's own process (hbp-selfchange.service).
    for name in ("hbp-life", "hbp-night", "hbp-battery", "hbp-coordinator"):
        unit = _unit(folder / f"{name}.service")
        assert unit["ReadOnlyPaths"] == ["/srv/hbp/life/human-brain-project"], name
        assert all(p.startswith("-/srv/hbp/life/human-brain-project/") for p in unit["ReadWritePaths"][0].split()[1:])
        assert any("PYTHONNOUSERSITE=1" in e for e in unit["Environment"]), name
    assert any("HBP_SELFCHANGE_SOCKET=/run/hbp-selfchange/selfchange.sock" in e for e in life["Environment"])
    gate = _unit(folder / "hbp-selfchange.service")
    assert gate["User"] == ["hbp-selfchange"] and gate["ReadWritePaths"] == ["/srv/hbp/life/human-brain-project"]
    assert gate["PrivateNetwork"] == ["yes"] and "ProtectKernelTunables" not in gate     # /proc stays whole for the sandbox
    assert gate["ExecStart"][0].startswith("/srv/hbp/code/.venv/bin/python -I /srv/hbp/code/brain/guard/gatekeeper.py serve")
    assert "--life-uid hbp-life --owner-uid ${HBP_OWNER}" in gate["ExecStart"][0]
    assert "/srv/hbp/research" in life["InaccessiblePaths"][0] and "/srv/hbp/record" in life["InaccessiblePaths"][0]
    assert any("HBP_RECORD_SOCKET=/run/hbp-record/record.sock" in e for e in life["Environment"])
    assert "hbp-record.service" in life["Wants"][0] and "hbp-record.service" in life["After"][0]
    assert life["IPAddressDeny"] == ["any"]
    for name in ("hbp-night", "hbp-battery", "hbp-coordinator"):
        assert _unit(folder / f"{name}.service")["User"] == ["hbp-life"]
    record = _unit(folder / "hbp-record.service")
    assert record["User"] == ["hbp-record"] and record["Group"] == ["hbp-research"]
    assert record["ReadWritePaths"] == ["/srv/hbp/research"] and record["PrivateNetwork"] == ["yes"]
    assert "--life-user hbp-life" in record["ExecStart"][0] and "--admin-user ${HBP_OWNER}" in record["ExecStart"][0]
    page = _unit(folder / "hbp-research-page.service")
    assert page["SupplementaryGroups"] == ["hbp-research"] and "ReadWritePaths" not in page
    assert "--token-file /srv/hbp/research/.token" in page["ExecStart"][0]
    anchor = _unit(folder / "hbp-anchor.service")
    assert anchor["User"] == ["hbp-record"] and "anchor push" in anchor["ExecStart"][0]
    assert _unit(folder / "hbp-anchor.timer")["OnCalendar"]
    # The single-user units are still there, unchanged in purpose.
    assert (REPO / "deploy" / "systemd" / "hbp-life.service").exists()

    if not shutil.which("systemd-analyze"):
        pytest.skip("systemd-analyze is not here")
    copies = tmp_path / "units"
    copies.mkdir()
    for path in [*services, *folder.glob("*.timer")]:
        (copies / path.name).write_text(path.read_text().replace("/srv/hbp/code/.venv/bin/python", sys.executable))
    for path in sorted(copies.iterdir()):
        done = subprocess.run(["systemd-analyze", "verify", "--man=no", str(path)], capture_output=True,
                              text=True, timeout=60)
        problems = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
        assert done.returncode == 0 and not problems, (path.name, problems)


# ------------------------------------------------------------------ system_check
def test_system_check_sees_the_accounts_the_writer_and_the_anchor(tmp_path, monkeypatch):
    import pwd

    import system_check as sc

    me = pwd.getpwuid(ME).pw_name
    monkeypatch.setattr(sc, "RECORD_ACCOUNT", me)        # the record here is owned by this account
    life = (ME + 7000, {ME + 7000})
    units = tmp_path / "units"
    units.mkdir()
    (units / "hbp-life.service").write_text("[Service]\nUser=hbp-life\n")
    lookup = {"hbp-life": life, me: (ME, {os.getgid()})}.get
    clock = Clock()
    writer = _writer(tmp_path, life=(life[0],), admin=(ME,), clock=clock)
    try:
        record = tmp_path / "record"
        os.chmod(record, 0o750)
        with _remote(tmp_path) as owner:                 # rows on disk to anchor
            owner.note("the owner was here")
            owner.flush()
        assert anchors.push(record, record / "anchors.jsonl", [anchors.Folder(tmp_path / "other")],
                            clock=clock)[0] == 0
        checklist = sc.Checklist()
        sc.check_accounts(checklist, record, str(_socket(tmp_path)), None, owner_paths=[], unit_dir=units,
                          unit=lambda name: {"User": "hbp-life", "MainPID": "4242", "ProtectHome": "yes"},
                          lookup=lambda name: lookup(name), process_uid=lambda pid: life[0], now=clock.now + 3600)
        found = {c.name: c for c in checklist.checks}
        assert found["life's account"].state == sc.OK, found["life's account"]
        assert found["owner's tokens"].state == sc.OK
        assert found["record's owner"].state == sc.OK, found["record's owner"]
        assert found["record's writer"].state == sc.OK, found["record's writer"]
        assert found["daily anchor"].state == sc.OK, found["daily anchor"]

        # Wrong: the life as someone else, its home not protected and a token it could read,
        # an old anchor.
        token = tmp_path / "owner" / ".config" / "hbp" / "world-admin-token"
        token.parent.mkdir(parents=True)
        token.write_text("secret")
        os.chmod(token, 0o644)
        checklist = sc.Checklist()
        sc.check_accounts(checklist, record, str(_socket(tmp_path)), None,
                          owner_paths=[tmp_path / "owner" / ".config" / "hbp"], unit_dir=units,
                          unit=lambda name: {"User": "hbp-life", "MainPID": "4242", "ProtectHome": "no"},
                          lookup=lambda name: lookup(name), process_uid=lambda pid: ME,
                          readable=lambda path, uid, gids: bool(path.stat().st_mode & 0o004),
                          now=clock.now + 30 * 3600)
        found = {c.name: c for c in checklist.checks}
        assert found["life's account"].state == sc.FAIL
        assert found["owner's tokens"].state == sc.FAIL and "world-admin-token" in found["owner's tokens"].detail
        assert found["daily anchor"].state == sc.FAIL and "30 hours" in found["daily anchor"].detail
    finally:
        writer.stop()

    # A writer that lets this account in only as the life, or not at all: it refuses.
    other = tmp_path / "second"
    other.mkdir()
    writer = Recorder(other / "record", other / "w.sock", [ME + 1], [], log=lambda text: None).start()
    try:
        checklist = sc.Checklist()
        sc._check_writer(checklist, str(other / "w.sock"), life, (ME, set()))
        assert checklist.checks[0].state == sc.OK and "refuses this account" in checklist.checks[0].detail
        checklist = sc.Checklist()
        sc._check_writer(checklist, str(other / "w.sock"), life, (ME + 99, set()))
        assert checklist.checks[0].state == sc.FAIL and f"runs as uid {ME}, not" in checklist.checks[0].detail
    finally:
        writer.stop()
    # Mode bits: another account cannot read an owner-only file; root reads anything.
    secret = tmp_path / "secret"
    secret.write_text("x")
    os.chmod(secret, 0o600)
    assert not sc.readable_by(secret, ME + 7000, {ME + 7000})
    assert sc.readable_by(secret, 0, set())
    # Not installed: one line says so, nothing red.
    checklist = sc.Checklist()
    sc.check_accounts(checklist, tmp_path / "nowhere", None, None, unit_dir=tmp_path / "no-units")
    assert [c.state for c in checklist.checks] == [sc.SKIP]


def test_a_refusal_at_the_door_is_read_even_when_the_request_could_not_be_sent(tmp_path, monkeypatch):
    """On a busy machine the writer can refuse and close before the client's hello is
    sent: the client must still read the refusal waiting for it, not call the writer gone."""
    from brain.research import recorder

    accounts = []
    writer = _writer(tmp_path, life=(5001,), admin=(5002,), max_clients=1,
                     credentials=lambda conn: (4242, accounts.pop(0), 4242))
    real_send = recorder.send_message
    try:
        accounts.append(5001)
        life = _remote(tmp_path)
        calls = []

        def send_after_the_close(conn, message, timeout=None):
            if message.get("op") == "hello" and not calls:
                calls.append(1)
                import time as _time
                _time.sleep(0.3)                      # the writer has refused and closed by now
                raise BrokenPipeError(32, "Broken pipe")
            return real_send(conn, message, timeout=timeout)

        monkeypatch.setattr(recorder, "send_message", send_after_the_close)
        accounts.append(5001)
        with pytest.raises(RecorderRefused, match="at once"):
            _remote(tmp_path)
        monkeypatch.setattr(recorder, "send_message", real_send)
        life.close()
    finally:
        writer.stop()
