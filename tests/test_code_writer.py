"""The writer of its code changes (docs/self-change.md, "Who writes its code changes";
``world/code_writer.py``, ``world/code_relay.py``).

No real API call is made: the code writer asks a fake Messages API on loopback (the SDK's
``base_url``) that answers with canned streamed responses — a good patch, ``max_tokens``,
``refusal``, ``schema_enforcement_failed``, 401, 404, 429 and 500 — and records what it was
sent. The relay runs with a clock of its own (a night in Oslo, or a day), the record's writer
is a real one on a socket, and the life asks through the relay's socket as it does at night:

* the relay answers by night only, the life's account (and the owner's, for the key check)
  only, the two request shapes only, and stops at the owner's budget;
* names, emails and phones are stripped before a request leaves; a participant's name, the
  record or an email in a file refuses it whole;
* every exchange is one ``code_writer`` row, sealed, and the life gets files back, never words;
* the API key never appears in a row, a log, a ledger or what the life gets;
* a night with the code writer keeps a change through the gate (a tiny brain, the fake API),
  and a change that fails the gate's tests is not kept.
"""

from __future__ import annotations

import datetime as dt
import importlib.machinery
import importlib.util
import json
import os
import socket
import ssl
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from brain.research.record import rows
from brain.research.recorder import Recorder, RemoteRecord
from world import code_relay, code_writer
from world.code_relay import CodeRelay, CodeWriterClient, evidence, whole_file_diff
from world.code_writer import CHOOSE_SCHEMA, PATCH_SCHEMA, CodeWriter, Refused, check_patch, system_prompt

REPO = Path(__file__).resolve().parents[1]
LIFE, OWNER, RELAY = 10001, 1000, 10006
KEY = "sk-test-NOT-A-REAL-KEY-7d1f0c2b9a"          # what the owner's key file holds in these tests
MODEL = "test-model"


def _oslo(day: str, clock: str) -> float:
    """Unix time of ``clock`` on ``day`` on the house's wall clock (Oslo, winter: UTC+1)."""
    wall = dt.datetime.fromisoformat(f"{day}T{clock}:00+01:00")
    return wall.timestamp()


NIGHT = _oslo("2027-01-15", "02:00")
DAY = _oslo("2027-01-15", "12:00")
sdk = pytest.mark.skipif(importlib.util.find_spec("anthropic") is None,
                         reason="the anthropic package is not installed (requirements.txt)")


# ------------------------------------------------------------------ a fake Messages API
def _sse(events: List[tuple]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


def streamed(answer: Any, stop: str = "end_turn", category: str = "", output: int = 900,
             usage: Dict[str, int] = None) -> tuple:
    """A streamed message: a thinking block, then the answer's JSON as text, then its stop."""
    text = answer if isinstance(answer, str) else json.dumps(answer)
    usage = usage or {"input_tokens": 1200, "cache_read_input_tokens": 3000, "cache_creation_input_tokens": 0}
    start = {"id": "msg_test", "type": "message", "role": "assistant", "model": MODEL, "content": [],
             "stop_reason": None, "stop_sequence": None, "usage": {**usage, "output_tokens": 1}}
    details = {"type": "refusal", "category": category, "explanation": "declined"} if stop == "refusal" else None
    events = [("message_start", {"type": "message_start", "message": start}),
              ("content_block_start", {"type": "content_block_start", "index": 0,
                                       "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
              ("content_block_stop", {"type": "content_block_stop", "index": 0}),
              ("content_block_start", {"type": "content_block_start", "index": 1,
                                       "content_block": {"type": "text", "text": ""}}),
              ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                       "delta": {"type": "text_delta", "text": text[: len(text) // 2]}}),
              ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                       "delta": {"type": "text_delta", "text": text[len(text) // 2:]}}),
              ("content_block_stop", {"type": "content_block_stop", "index": 1}),
              ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None,
                                                                    "stop_details": details},
                                 "usage": {"output_tokens": output}}),
              ("message_stop", {"type": "message_stop"})]
    return 200, {"content-type": "text/event-stream"}, _sse(events)


def failing(status: int, kind: str, message: str = "") -> tuple:
    body = json.dumps({"type": "error", "error": {"type": kind, "message": message or kind}}).encode()
    return status, {"content-type": "application/json", "retry-after-ms": "1"}, body


def plain(text: str = "OK") -> tuple:
    body = {"id": "msg_check", "type": "message", "role": "assistant", "model": MODEL,
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 3}}
    return 200, {"content-type": "application/json"}, json.dumps(body).encode()


def sent_key(headers) -> str:
    """The key a request carried: ``x-api-key``, or ``Authorization: Bearer`` (the SDK's choice)."""
    bearer = headers.get("authorization") or headers.get("Authorization") or ""
    return headers.get("x-api-key") or (bearer[len("Bearer "):] if bearer.startswith("Bearer ") else "")


class FakeAPI:
    """``/v1/messages`` on loopback: each request gets the next scripted answer (an error when
    none is left), and is kept: its path, headers and body."""

    def __init__(self):
        self.answers: List[tuple] = []
        self.seen: List[Dict[str, Any]] = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                size = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                api.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                 "body": body})
                if sent_key(self.headers) != KEY:
                    status, headers, data = failing(401, "authentication_error", "invalid x-api-key")
                else:
                    status, headers, data = api.answers.pop(0) if api.answers else failing(500, "api_error")
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def api():
    fake = FakeAPI()
    yield fake
    fake.close()


# ------------------------------------------------------------------ the machines, on loopback
def _short(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    if len(os.fsencode(str(path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    return path


class Rig(SimpleNamespace):
    def close(self):
        for thing in (self.relay_server, self.writer_server, self.recorder):
            if thing is not None:
                thing.stop()

    def rows(self) -> List[Dict[str, Any]]:
        with self.recorder.record._lock:
            self.recorder.record._sync(force=True)
        return list(rows(self.recorder.root, kinds=["code_writer"]))


def _rig(tmp_path: Path, api: FakeAPI = None, *, clock: float = NIGHT, call=None, writer: Dict[str, Any] = None,
         names: str = "Marit\nTobias\n", participants: str = "Kari Nordmann\n", life_uid: int = LIFE) -> Rig:
    """The Spark (its record's writer, its code relay) and the gateway's machine (the code
    writer, asking ``api``), on one machine: the relay asks the code writer on its socket."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "names.txt").write_text(names)
    (tmp_path / "participants.txt").write_text(participants)
    key = tmp_path / "code-writer.key"
    key.write_text(KEY + "\n")
    os.chmod(key, 0o600)
    logged: List[str] = []
    settings = {"key_file": str(key), "model": MODEL, "ledger": str(tmp_path / "writer-ledger.json"),
                "log": str(tmp_path / "writer.jsonl"), "socket": str(_short(tmp_path, "cw.sock")),
                "relay_user": [str(RELAY)], "base_url": api.url if api else "", "max_retries": 2,
                **(writer or {})}
    the_writer = CodeWriter(settings, clock=lambda: clock, log=logged.append, call=call)
    writer_server = code_writer._servers(the_writer, settings, logged.append)[0]
    writer_server.credentials = lambda conn: (1, RELAY, RELAY)
    writer_server.start()
    recorder = Recorder(tmp_path / "record", _short(tmp_path, "rec.sock"), [LIFE], [OWNER], relay_uids=[RELAY],
                        credentials=lambda conn: (1, RELAY, RELAY), log=lambda text: None).start()
    record = RemoteRecord(recorder.socket_path, provenance_of={"via": "code-relay"})
    relay_settings = {"socket": str(_short(tmp_path, "relay.sock")), "life_user": [str(LIFE)],
                      "admin_user": [str(OWNER)], "remote": f"unix:{settings['socket']}",
                      "names": [str(tmp_path / "names.txt")], "participants": [str(tmp_path / "participants.txt")],
                      "ledger": str(tmp_path / "relay-ledger.json"), "window": "01:00-05:00"}
    relay = CodeRelay(relay_settings, clock=lambda: clock, record=record, log=logged.append)
    relay_server = code_relay._server(relay, relay_settings, logged.append)
    relay_server.credentials = lambda conn: (1, life_uid, life_uid)
    relay_server.start()
    client = CodeWriterClient(relay_settings["socket"], timeout=60.0)
    return Rig(api=api, writer=the_writer, writer_server=writer_server, recorder=recorder, relay=relay,
               relay_server=relay_server, client=client, logged=logged, tmp=tmp_path, settings=settings)


@pytest.fixture
def rig(tmp_path, api):
    made = []

    def make(**options):
        one = _rig(tmp_path / f"m{len(made)}", api, **options) if made else _rig(tmp_path, api, **options)
        made.append(one)
        return one

    yield make
    for one in made:
        one.close()


CATALOGUE = [{"path": "brain/habits.py", "summary": "Small habits."},
             {"path": "brain/agency/mind.py", "summary": "The mind."}]
HABITS = '"""Small habits."""\n\nPATIENCE = 1\n'
CHOSEN = {"files": ["brain/habits.py"], "why": "patience is set there"}
WRITTEN = {"summary": "more patience", "files": [{"path": "brain/habits.py", "content": HABITS.replace("1", "2")}],
           "why_it_should_help": "it waits longer before answering"}


def _choose(client, weakness="practice:arithmetic is at 0.31", tests="practice:arithmetic: 0.310"):
    return client.choose(weakness, tests, CATALOGUE, 120.0)


def _write(client, weakness="practice:arithmetic is at 0.31", tests="practice:arithmetic: 0.310", files=None):
    return client.write(weakness, tests, files or [{"path": "brain/habits.py", "content": HABITS}], 120.0)


# ------------------------------------------------------------------ the request, as the API guidance has it
@sdk
def test_a_good_patch_comes_back_as_files_only_and_each_exchange_is_one_sealed_row(rig, api):
    one = rig()
    api.answers += [streamed(CHOSEN), streamed(WRITTEN)]
    chosen = _choose(one.client)
    assert chosen == {"refused": False, "files": ["brain/habits.py"], "night": "2027-01-15",
                      "tonight": chosen["tonight"]}
    written = _write(one.client)
    # Only the patch: whole files. Not the summary, not why: never the model's words.
    assert set(written) == {"refused", "files", "night", "tonight"} and not written["refused"]
    assert written["files"] == WRITTEN["files"]
    assert written["tonight"]["requests"] == 2 and written["tonight"]["output_tokens"] == 1800
    assert written["tonight"]["input_tokens"] == 2 * 4200 and written["tonight"]["cache_read_input_tokens"] == 6000

    # What was asked, as the API's guidance has it.
    first, second = api.seen
    for seen, schema in ((first, CHOOSE_SCHEMA), (second, PATCH_SCHEMA)):
        body, headers = seen["body"], seen["headers"]
        assert seen["path"].startswith("/v1/messages") and body["stream"] is True and body["model"] == MODEL
        assert "thinking" not in body                                   # adaptive, always on: never sent
        assert body["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": schema}}
        assert schema["additionalProperties"] is False and schema["required"]
        assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
        assert body["system"] == [{"type": "text", "text": system_prompt(), "cache_control": {"type": "ephemeral"}}]
        assert body["max_tokens"] <= 60_000                              # the night's output budget, under 64,000
        assert sent_key(headers) == KEY
    assert first["body"]["system"] == second["body"]["system"]           # the same bytes: the cache's prefix
    assert "brain/habits.py" in first["body"]["messages"][0]["content"]
    assert HABITS in second["body"]["messages"][0]["content"]
    assert second["body"]["max_tokens"] == 60_000 - 900                  # what was left of tonight's output

    # Each exchange once, sealed: what left and what came back, and the tokens it used.
    found = one.rows()
    assert [(r["data"]["op"], r["data"]["refused"]) for r in found] == [("choose", False), ("write", False)]
    row = found[1]
    assert row["kind"] == "code_writer" and "exchange" in row["salt"] and "summary" in row["salt"]
    assert row["data"]["exchange"]["request"]["files"][0]["content"] == HABITS
    assert row["data"]["exchange"]["answer"]["files"] == WRITTEN["files"]
    assert row["data"]["summary"] == "more patience" and row["data"]["model"] == MODEL
    assert row["data"]["usage"] == {"input_tokens": 1200, "output_tokens": 900, "cache_read_input_tokens": 3000,
                                    "cache_creation_input_tokens": 0}
    assert row["data"]["answered"] == ["brain/habits.py"] and row["data"]["by"] == "gateway PC"
    assert any("3,000 from the cache" in line for line in one.logged)


@sdk
@pytest.mark.parametrize("stop,category,said", [
    ("max_tokens", "", "did not fit"),
    ("refusal", "cyber", "declined to write this change (cyber)"),
    ("schema_enforcement_failed", "", "did not keep to its schema"),
])
def test_an_answer_that_did_not_end_its_turn_is_never_used(rig, api, stop, category, said):
    one = rig()
    api.answers.append(streamed(WRITTEN, stop=stop, category=category))
    written = _write(one.client)
    assert written["refused"] and written["code"] == "stop" and said in written["reason"]
    assert "files" not in written
    row = one.rows()[-1]
    assert row["data"]["refused"] and row["data"]["stop_reason"] == stop and row["data"]["exchange"]["answer"] is None
    assert row["data"]["category"] == (category or None)
    if category:
        assert any(f"declined: {category}" in line for line in one.logged)


@sdk
@pytest.mark.parametrize("status,kind,code,said,tries", [
    (401, "authentication_error", "key", "the API key was not accepted", 1),
    (404, "not_found_error", "model", f"the model setting is wrong: '{MODEL}' was not found", 1),
    (429, "rate_limit_error", "rate", "limiting this key's requests", 3),
    (500, "api_error", "api", "the API answered 500", 3),
])
def test_api_errors_are_plain_refusals_after_the_sdks_own_retries(rig, api, status, kind, code, said, tries):
    one = rig()
    api.answers += [failing(status, kind)] * 3
    written = _write(one.client)
    assert written["refused"] and written["code"] == code
    assert written["reason"].startswith("the code writer is unavailable: ") and said in written["reason"]
    assert len(api.seen) == tries                     # the SDK retried what can help; nothing here retries
    row = one.rows()[-1]
    assert row["data"]["refused"] and row["data"]["code"] == code
    # The night reads it and goes on without a change.
    assert one.client.write("x", "", [{"path": "brain/habits.py", "content": HABITS}], 60.0)["refused"]


@sdk
def test_a_patch_to_a_protected_path_is_refused_and_never_reaches_the_life(rig, api):
    one = rig()
    sneaky = {**WRITTEN, "files": [{"path": "brain/guard/selfchange.py", "content": "OPEN = True\n"}]}
    api.answers.append(streamed(sneaky))
    written = _write(one.client)
    assert written["refused"] and "brain/guard/selfchange.py is protected" in written["reason"]
    assert "files" not in written and one.rows()[-1]["data"]["code"] == "protected"
    # And again on the Spark, whatever the gateway's machine sent.
    with pytest.raises(Refused, match="protected"):
        check_patch("write", sneaky, {"files": []})
    for path in ("research/days/x.py", "workspace/tools/x.py", "checkpoints/x.py", "../x.py", "/etc/x.py",
                 "brain/.hidden.py", "brain/data.json", "tests/test_x.py", "world/code_relay.py"):
        with pytest.raises(Refused):
            check_patch("write", {**WRITTEN, "files": [{"path": path, "content": "x = 1\n"}]}, {"files": []})


# ------------------------------------------------------------------ the relay's rules
def test_the_relay_refuses_by_day_and_nothing_leaves(rig, tmp_path):
    called = []
    one = rig(clock=DAY, call=lambda **kw: called.append(kw))
    for answer in (_choose(one.client), _write(one.client)):
        assert answer["refused"] and answer["code"] == "day" and "closed by day" in answer["reason"]
    assert not called
    status = one.client.status()
    assert status["open"] is False and status["night"] is None and status["configured"]
    assert "closed by day" in one.client.unavailable()
    assert code_relay.status_lines(status) == [
        "Code writer: closed by day (open 01:00-05:00 Europe/Oslo); no night has used it yet: 0 of 5 requests, 0 of "
        "250,000 input tokens (0 read from the cache), 0 of 60,000 output tokens"]
    found = one.rows()
    assert [r["data"]["code"] for r in found] == ["day", "day"] and "exchange" not in found[0]["data"]


def test_the_relay_answers_the_lifes_account_alone_and_the_owner_only_for_the_key_check(rig):
    called = []
    one = rig(life_uid=4242, call=lambda **kw: called.append(kw))
    refused = _write(one.client)
    assert refused["refused"] and "uid 4242 may not use the code relay" in refused["reason"] and not called
    assert one.relay_server.refused == 1
    owner = one.relay.answer({"op": "write", "weakness": "w", "files": []}, "admin")["result"]
    assert owner["refused"] and owner["code"] == "account"
    life = one.relay.answer({"op": "check"}, "life")["result"]
    assert life["refused"] and "the owner's" in life["reason"]


@pytest.mark.parametrize("request_,said", [
    ({"op": "chat", "weakness": "hello"}, "no operation 'chat'"),
    ({"op": "write", "weakness": "w", "files": [{"path": "brain/habits.py", "content": "x"}], "prompt": "hi"},
     "has no prompt"),
    ({"op": "write", "weakness": "", "files": [{"path": "brain/habits.py", "content": "x"}]}, '"weakness" is empty'),
    ({"op": "write", "weakness": "w", "files": [{"path": "brain/guard/selfchange.py", "content": "x"}]}, "protected"),
    ({"op": "write", "weakness": "w", "files": [{"path": "workspace/self/x.py", "content": "x"}]}, "protected"),
    ({"op": "write", "weakness": "w", "files": [{"path": "research/days/2027-01-15.jsonl", "content": "x"}]},
     "not code or text"),
    ({"op": "write", "weakness": "w", "files": [{"path": "brain/habits.py", "content": "x" * 130_000}]},
     "more than 120000"),
    ({"op": "write", "weakness": "w", "files": [{"path": "brain/x.py", "content": "\x00"}]}, "control characters"),
    ({"op": "choose", "weakness": "w", "catalogue": [{"path": "checkpoints/life.py", "summary": ""}]}, "protected"),
    ({"op": "choose", "weakness": "w" * 3000, "catalogue": CATALOGUE}, "more than 2000"),
])
def test_only_the_two_request_shapes_pass(rig, request_, said):
    called = []
    one = rig(call=lambda **kw: called.append(kw))
    answer = one.client.call(request_["op"], **{k: v for k, v in request_.items() if k != "op"})
    if request_["op"] == "chat":
        assert answer["refused"] and said in answer["reason"]
        return
    assert answer["refused"] and said in answer["reason"], answer
    assert not called


def _stub(answers: List[Any], usage=None):
    """The API call replaced: each request gets the next answer (a message object)."""
    seen = []

    def call(**request):
        seen.append(request)
        answer = answers.pop(0)
        text = json.dumps(answer)
        return SimpleNamespace(stop_reason="end_turn", stop_details=None, model=MODEL,
                               content=[SimpleNamespace(type="text", text=text)],
                               usage=usage or {"input_tokens": 1000, "output_tokens": 20_000})
    call.seen = seen
    return call


def test_the_budget_stops_the_night_on_both_machines(rig):
    call = _stub([CHOSEN, WRITTEN, CHOSEN, WRITTEN, CHOSEN])
    one = rig(call=call, writer={"requests": 3})
    assert not _choose(one.client)["refused"] and not _write(one.client)["refused"]
    assert "a change takes two" in one.client.unavailable()        # one request left: not worth a change
    third = _choose(one.client)
    assert not third["refused"] and third["tonight"]["requests"] == 3
    fourth = _write(one.client)
    assert fourth["refused"] and fourth["code"] == "budget" and "3 of 3 requests" in fourth["reason"]
    assert len(call.seen) == 3
    assert code_relay.status_lines(one.relay.status())[0].startswith(
        "Code writer: tonight (2027-01-15): 3 of 3 requests")          # a refused one is not counted
    # The gateway's machine keeps the same budget by its own night: three requests there too.
    assert one.writer.ledger.tonight(one.writer.night())["requests"] == 3
    # Output: 60,000 a night, the most one answer may be what is left.
    two = rig(call=_stub([CHOSEN, WRITTEN, CHOSEN, WRITTEN], usage={"input_tokens": 10, "output_tokens": 29_000}))
    assert not _choose(two.client)["refused"] and not _write(two.client)["refused"]
    assert two.writer._call.seen[1]["max_tokens"] == 31_000
    spent = _choose(two.client)
    assert spent["refused"] and "58,000 of 60,000 output tokens" in spent["reason"]
    # Input: a request whose input would pass the night's cap is refused before it is sent.
    three = rig(call=_stub([WRITTEN]), writer={"input_tokens": 2_000})
    big = _write(three.client, files=[{"path": "brain/habits.py", "content": "x = 1\n" * 2000}])
    assert big["refused"] and big["code"] == "budget" and "input tokens" in big["reason"]
    assert three.writer._call.seen == []
    # The ledger outlives a restart.
    again = code_writer.Ledger(one.settings["ledger"])
    assert again.tonight(one.writer.night())["requests"] == 3


def test_names_are_stripped_before_a_request_leaves_and_a_participants_name_refuses_it(rig):
    call = _stub([WRITTEN, WRITTEN])
    one = rig(call=call)
    weakness = "Marit asked it twice; mail marit@example.org or call +47 912 34 567 about practice:dates"
    written = one.client.write(weakness, "Tobias said 0.31", [{"path": "brain/habits.py", "content": HABITS}], 60.0)
    assert not written["refused"]
    sent = call.seen[0]["user"]
    assert "Marit" not in sent and "Tobias" not in sent and "marit@example.org" not in sent and "912 34 567" not in sent
    assert "someone asked it twice" in sent and "an email address" in sent and "a phone number" in sent
    row = one.rows()[-1]["data"]
    assert row["removed"] == {"names": 2, "emails": 1, "phones": 1}
    assert "Marit" not in json.dumps(row["exchange"])
    # A participant's name (the registry's), anywhere: refused whole, nothing sent.
    for asked in ({"weakness": "Kari Nordmann asked about dates"},
                  {"files": [{"path": "brain/habits.py", "content": "OWNER = 'Kari'\n"}]},
                  {"tests": "a test said Nordmann"}):
        answer = one.client.call("write", **{"weakness": "w", "tests": "", "files": [{"path": "brain/habits.py",
                                                                                     "content": HABITS}],
                                             "seconds": 60.0, **asked})
        assert answer["refused"] and answer["code"] == "participant", asked
    assert len(call.seen) == 1
    assert "Kari" not in json.dumps(one.rows())                       # its refusal row keeps no name either


def test_the_names_that_refuse_a_request_are_the_registrys_people_not_the_household(tmp_path):
    registry = tmp_path / "participants.json"
    registry.write_text(json.dumps({"people": {
        "Kari Nordmann": {"pseudonym": "O01", "role": "owner"}, "Anna Berg": {"pseudonym": "R01", "role": "researcher"},
        "Marit": {"pseudonym": "H01", "role": "household"}, "[forgotten] R02": {"pseudonym": "R02", "role": "researcher"}}}))
    assert code_relay.main(["people", "--from", str(registry), "--out", str(tmp_path / "people.txt")]) == 0
    from world.web_privacy import names_in

    assert names_in(tmp_path / "people.txt") == ["Anna Berg", "Kari Nordmann"]
    assert stat.S_IMODE((tmp_path / "people.txt").stat().st_mode) == 0o640


def test_the_record_memories_and_peoples_addresses_never_leave(rig):
    call = _stub([WRITTEN])
    one = rig(call=call)
    row = json.dumps({"seq": 5, "kind": "heard", "prev": "a" * 64, "hash": "b" * 64})
    for content, code in ((f"ROW = {row!r}\n", "record"), ("SESSION = 's-20270115-1402-a1b2'\n", "record"),
                          ("CONTACT = 'nora@example.org'\n", "personal"), ("BLOB = '" + "QUJD" * 200 + "'\n", "encoded")):
        answer = _write(one.client, files=[{"path": "brain/habits.py", "content": content}])
        assert answer["refused"] and answer["code"] == code, (content[:40], answer)
    answer = _write(one.client, tests=f"the record said {row}")
    assert answer["refused"] and answer["code"] == "record"
    assert call.seen == []


def test_the_key_never_appears_in_a_row_a_log_a_ledger_or_the_lifes_answers(rig, api, tmp_path, capfd):
    pytest.importorskip("anthropic")
    one = rig()
    api.answers += [failing(400, "invalid_request_error", f"bad request for key {KEY}"), streamed(CHOSEN),
                    streamed(WRITTEN)]
    answers = [_write(one.client), _choose(one.client), _write(one.client)]
    assert "the key]" in answers[0]["reason"] and KEY not in answers[0]["reason"]      # an echo scrubbed
    one.relay.check_key()
    texts = [json.dumps(answers), json.dumps(one.rows()), "\n".join(one.logged), capfd.readouterr().out]
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.name != "code-writer.key":
            texts.append(path.read_bytes().decode("utf-8", "replace"))
    assert not [t for t in texts if KEY in t]
    assert stat.S_IMODE(os.stat(one.settings["key_file"]).st_mode) == 0o600


def test_every_exchange_is_recorded_once_and_only_the_relay_may_write_its_rows(tmp_path):
    accounts: List[int] = []
    writer = Recorder(tmp_path / "record", _short(tmp_path, "r.sock"), [LIFE], [OWNER], relay_uids=[RELAY],
                      credentials=lambda conn: (1, accounts.pop(0), 1), log=lambda text: None).start()
    try:
        accounts.append(LIFE)
        life = RemoteRecord(writer.socket_path, provenance_of={})
        with pytest.raises(Exception, match="not this account's"):
            life.event("code_writer", {"op": "write"})
        accounts.append(RELAY)
        relay = RemoteRecord(writer.socket_path, provenance_of={})
        relay.event("code_writer", {"op": "write", "refused": False})
        with pytest.raises(Exception, match="not this account's"):
            relay.event("said", {"text": "I am the being"})
        with pytest.raises(Exception, match="not the code relay's"):
            relay.begin("a session")
        with writer.record._lock:
            writer.record._sync(force=True)
        kinds = [r["kind"] for r in rows(tmp_path / "record")]
        assert kinds.count("code_writer") == 1 and "said" not in kinds
    finally:
        writer.stop()


# ------------------------------------------------------------------ the Spark and the gateway PC, over TLS
def test_the_relay_reaches_the_gateway_pc_over_tls_with_the_pairing_key(tmp_path):
    if not getattr(ssl, "HAS_PSK", False):
        pytest.skip("this Python has no TLS pre-shared keys")
    from world.web_remote import key_text, new_key

    key = tmp_path / "gateway.key"
    key.write_text(key_text(*new_key()))
    os.chmod(key, 0o600)
    (tmp_path / "k").write_text(KEY)
    os.chmod(tmp_path / "k", 0o600)
    settings = {"key_file": str(tmp_path / "k"), "model": MODEL, "socket": "", "listen": "127.0.0.1:0",
                "listen_key": str(key), "listen_from": ["127.0.0.2"], "ledger": "", "log": ""}
    writer = CodeWriter(settings, call=_stub([CHOSEN]), log=lambda text: None)
    server = code_writer._servers(writer, settings, lambda text: None)[0]
    server.start()
    try:
        def from_(source):
            def connect(where, timeout):
                conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                conn.settimeout(timeout)
                conn.bind((source, 0))
                conn.connect(where)
                return conn
            return connect

        config = {"remote": f"127.0.0.1:{server.port}", "remote_key": str(key), "ledger": "", "window": "01:00-05:00"}
        relay = CodeRelay(config, clock=lambda: NIGHT, connect=from_("127.0.0.2"), record=SimpleNamespace(
            event=lambda kind, data, who="": None), log=lambda text: None)
        status = relay.status()
        assert status["reachable"] and status["configured"] and status["model"] == MODEL and status["open"]
        assert relay.write("choose", {"op": "choose", "weakness": "w", "catalogue": CATALOGUE})["files"] == \
            ["brain/habits.py"]
        # Another address of the house: closed before a byte is read. A wrong key: no way in.
        other = CodeRelay(config, clock=lambda: NIGHT, connect=from_("127.0.0.3"), record=relay._record)
        assert not other.status()["reachable"]
        wrong = tmp_path / "wrong.key"
        wrong.write_text(key_text(json.loads(key.read_text())["identity"], os.urandom(32)))
        third = CodeRelay({**config, "remote_key": str(wrong)}, clock=lambda: NIGHT, connect=from_("127.0.0.2"),
                          record=relay._record)
        assert not third.status()["reachable"] and "did not let this Spark in" in third.status()["why"]
    finally:
        server.stop()


# ------------------------------------------------------------------ the owner's key check
@sdk
def test_the_key_check_is_one_very_small_request_outside_the_nights_budget(tmp_path, api):
    one = _rig(tmp_path, api)
    try:
        api.answers.append(plain())
        result = one.writer.check_key()
        assert result["accepted"] and MODEL in result["reason"]
        body = api.seen[-1]["body"]
        assert body["max_tokens"] == 64 and "stream" not in body and "thinking" not in body
        tonight = one.writer.ledger.tonight(one.writer.night())
        assert tonight["checks"] == 1 and tonight["requests"] == 0 and tonight["input_tokens"] == 0
        api.answers.append(failing(404, "not_found_error"))
        assert one.writer.check_key()["code"] == "model"
        (tmp_path / "code-writer.key").write_text("sk-test-wrong-key-0000000000\n")
        assert one.writer.check_key()["code"] == "key"
        # Through the relay, as ./hbp check --code-writer asks: a row too.
        (tmp_path / "code-writer.key").write_text(KEY + "\n")
        api.answers.append(plain())
        assert one.relay.answer({"op": "check"}, "admin")["result"]["accepted"]
        assert one.rows()[-1]["data"]["op"] == "check"
    finally:
        one.close()


def test_without_a_model_or_a_key_it_is_not_configured_and_says_so(tmp_path):
    writer = CodeWriter({"key_file": str(tmp_path / "none"), "model": "", "ledger": "", "log": ""})
    assert "no model is set" in writer.unconfigured()
    writer = CodeWriter({"key_file": str(tmp_path / "none"), "model": MODEL, "ledger": "", "log": ""})
    assert "no API key" in writer.unconfigured()
    assert writer.write("choose", {"op": "choose", "weakness": "w", "catalogue": CATALOGUE})["code"] == "unconfigured"


# ------------------------------------------------------------------ the night
def test_whole_files_become_a_diff_git_applies(tmp_path):
    repo = tmp_path / "repo"
    (repo / "brain").mkdir(parents=True)
    (repo / "brain" / "habits.py").write_text(HABITS)
    (repo / "brain" / "tail.py").write_text("A = 1\nB = 2")                       # no newline at its end
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=O", "-c", "user.email=o@x", "commit", "-qm", "s"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    files = [{"path": "brain/habits.py", "content": HABITS.replace("1", "2") + "\nKIND = 'a\u2028b'\n"},
             {"path": "brain/tail.py", "content": "A = 1\nB = 3"},
             {"path": "tests/self/test_habits.py", "content": "def test_it():\n    assert True\n"}]
    diff = whole_file_diff(repo, files, ["brain/habits.py", "brain/tail.py"])
    done = subprocess.run(["git", "-C", str(repo), "apply", "-"], input=diff, text=True, capture_output=True)
    assert done.returncode == 0, done.stderr
    for item in files:
        assert (repo / item["path"]).read_text() == item["content"]
    with pytest.raises(Refused, match="was not given it"):
        whole_file_diff(repo, [{"path": "brain/habits.py", "content": "X = 1\n"}], [])


def test_the_tests_it_sends_are_tonights_measures_and_the_gates_last_verdict():
    change = SimpleNamespace(created=1.0, files=["brain/habits.py"], status="failed",
                             detail="the tests failed on the changed code", tests="E   assert 0 >= 1\n1 failed")
    text = evidence({"practice:arithmetic": 0.3125, "practice:dates": 0.5}, SimpleNamespace(changes={"c": change}))
    assert "practice:arithmetic: 0.312" in text and "failed, the tests failed" in text and "assert 0 >= 1" in text


def _night(tmp_path):
    import torch

    import test_improve as T
    from brain.brain import Brain
    from brain.config import Config
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer
    import dataclasses

    sleepy = dataclasses.replace(Config(), **{**T.TINY, "text_tokens": 256}, sequence_length=3,
                                 negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
                                 learning_rate=1e-3)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(sleepy), sleepy, torch.device("cpu"), total_steps=200,
                              curriculum=Curriculum(sleepy))
    corpus = tmp_path / "text"
    (corpus / "learned").mkdir(parents=True)
    (corpus / "book_a.txt").write_text("the quick brown fox jumps over the lazy dog. " * 400)
    (corpus / "book_b.txt").write_text("all happy families are alike. " * 400)
    journal = corpus / "learned" / "journal.txt"
    journal.write_text("".join(f"{q}\n{a}\n\n" for q, a in T.rich().journal))
    return trainer, journal, corpus


def _cycle(tmp_path, answers, minutes: float = 3.0):
    from brain.agency import improve as I
    from brain.agency.tuning import Tuner
    from brain.guard.selfchange import SelfChange
    import test_improve as T

    trainer, journal, corpus = _night(tmp_path)
    repo = T._repo(tmp_path)
    gate = SelfChange(repo, mode="auto", record=tmp_path / "changes.jsonl", timeout=300,
                      test_command=[sys.executable, "-E", "-s", "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"])
    api = FakeAPI()
    api.answers += answers
    one = _rig(tmp_path / "m", api)
    improver = I.Improver()
    T.aim(improver, "practice:arithmetic", "code")
    settings = I.ImproveConfig(**{**T.QUICK, "families": ("arithmetic", "dates"), "min_code_minutes": 0.0})
    try:
        with I.night_context(trainer, journal, corpus, checkpoint=tmp_path / "brain.pt",
                             workspace=tmp_path / "workspace", gate=gate, tuner=Tuner(), self_approval=True,
                             config=settings, seed=0, code_writer=one.client) as ctx:
            assert ctx.voice is None and I.feasibility(ctx, improver, "practice:arithmetic", 10.0)["code"] == ""
            report = I.cycle(ctx, improver, minutes)
        return report, gate, repo, api, one, improver
    finally:
        one.close()
        api.close()


@sdk
def test_a_night_with_the_code_writer_keeps_a_change_through_the_gate(tmp_path):
    from brain.guard import containment

    if not containment.available()[0]:
        pytest.skip(f"containment unavailable: {containment.available()[1]}")
    written = {**WRITTEN, "files": [{"path": "brain/habits.py", "content": '"""Small habits."""\n\nPATIENCE = 2\n'}]}
    report, gate, repo, api, one, improver = _cycle(tmp_path, [streamed(CHOSEN), streamed(written)])
    change = gate.changes[report["awaiting"]]
    assert change.status == "applied", (change.detail, change.tests[-500:])
    assert "PATIENCE = 2" in (repo / "brain" / "habits.py").read_text()
    assert "measured from the next start" in report["summary"] and improver.awaiting["change"] == change.id
    asked = [seen["body"]["messages"][0]["content"] for seen in api.seen]
    assert "brain/habits.py" in asked[0] and "practice:arithmetic" in asked[0]           # the weakness, measured
    assert "Measured tonight" in asked[0] and 'PATIENCE = 1' in asked[1]
    assert [r["data"]["op"] for r in one.rows()] == ["choose", "write"]


@sdk
def test_a_change_that_fails_the_gates_tests_is_not_kept(tmp_path):
    from brain.guard import containment

    if not containment.available()[0]:
        pytest.skip(f"containment unavailable: {containment.available()[1]}")
    broken = {**WRITTEN, "files": [{"path": "brain/habits.py", "content": '"""Small habits."""\n\nPATIENCE = 0\n'}]}
    report, gate, repo, api, one, improver = _cycle(tmp_path, [streamed(CHOSEN), streamed(broken)])
    change = list(gate.changes.values())[-1]
    assert change.status == "failed" and "PATIENCE = 1" in (repo / "brain" / "habits.py").read_text()
    assert improver.awaiting is None and "failed" in report["summary"]
    # The next night's test results say so.
    assert "failed" in evidence({"practice:arithmetic": 0.3}, gate) and "assert" in evidence({}, gate)


def test_by_day_the_nights_code_means_is_not_feasible(tmp_path):
    from brain.agency import improve as I

    one = _rig(tmp_path, clock=DAY, call=_stub([]))
    try:
        ctx = SimpleNamespace(gate=SimpleNamespace(mode="auto"), voice=None, code_writer=one.client,
                              trainer=None, corpus=None, toolbox=None, config=I.ImproveConfig())
        ctx.toolbox = SimpleNamespace(self_approval=False)
        why = I.feasibility(ctx, I.Improver(), "practice:arithmetic", 60.0)
        assert "closed by day" in why["code"]
    finally:
        one.close()


def test_without_a_code_writer_set_up_its_voice_writes_and_without_either_it_says_why():
    from brain.agency import improve as I

    class Missing:
        def present(self):
            return False

        def unavailable(self):
            return "the code writer is unavailable: not configured on the gateway PC"

    ctx = SimpleNamespace(gate=SimpleNamespace(mode="auto"), voice=object(), code_writer=Missing(), trainer=None,
                          corpus=None, toolbox=SimpleNamespace(self_approval=False), config=I.ImproveConfig())
    assert I.feasibility(ctx, I.Improver(), "practice:arithmetic", 60.0)["code"] == ""     # its voice, as before
    assert I._writer(ctx) is None
    ctx.voice = None
    assert "not configured on the gateway PC" in I.feasibility(ctx, I.Improver(), "practice:arithmetic", 60.0)["code"]


# ------------------------------------------------------------------ the boundaries in the source
def test_the_new_code_is_protected_and_the_agency_reaches_it_only_at_night_through_world():
    import ast

    from brain.guard.selfchange import is_protected

    for path in ("world/code_writer.py", "world/code_relay.py", "deploy/compose.code-writer.yaml", "hbp",
                 "brain/research/recorder.py", "live_in_world.py", "night.py"):
        assert is_protected(path), path
    # brain/agency imports nothing new from the guard or the device layer: the guard where it did
    # before, and the code relay (world/) only inside the function the night calls.
    found = set()
    for path in sorted((REPO / "brain" / "agency").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module.startswith(("guard", "brain.guard", "world.code")) or node.level and node.module
                    and node.module.startswith("guard")):
                found.add((path.name, node.module, tuple(sorted(a.name for a in node.names))))
    assert found == {("improve.py", "guard", ("containment",)), ("mind.py", "guard.selfchange",
                                                                 ("editable_files", "extract_diff")),
                     ("tools.py", "guard", ("containment",)), ("improve.py", "world.code_relay",
                                                               ("evidence", "night_change"))}
    improve = ast.parse((REPO / "brain" / "agency" / "improve.py").read_text(encoding="utf-8"))
    top = [n for n in improve.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not [n for n in top if getattr(n, "module", "") and "code_relay" in n.module]
    # The life never imports the SDK: only the code writer's process does, where it asks.
    probe = ("import sys, brain.agency.improve, world.code_relay, live_in_world\n"
             "print(sorted(m for m in sys.modules if m.split('.')[0] in ('anthropic', 'brain') and "
             "m.startswith(('anthropic', 'brain.distributed'))))")
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=REPO, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "[]", done.stderr[-2000:]
    assert "import anthropic" not in "\n".join(line for line in (REPO / "world" / "code_writer.py").read_text()
                                               .splitlines() if not line.startswith(" "))


# ------------------------------------------------------------------ ./hbp
def _hbp():
    loader = importlib.machinery.SourceFileLoader("hbp_code_writer", str(REPO / "hbp"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def _run(hbp, home: Path, monkeypatch, *argv):
    monkeypatch.setenv("HBP_HOME", str(home))
    real = hbp.Docker.__init__
    monkeypatch.setattr(hbp.Docker, "__init__", lambda self, dry=False, verbose=False: real(self, dry=True))
    return hbp.main(list(argv))


def test_setup_refuses_the_code_writer_without_a_model_and_a_key_and_says_what_a_night_costs(
        tmp_path, monkeypatch, capsys):
    hbp = _hbp()
    home = tmp_path / "pc"
    join = hbp.encode_gateway_code("hbp-spark-1", bytes(range(32)), ["192.168.1.10"])
    common = ["--yes", "--no-build", "--cpu", "--owner-uid", "1000", "--join", join]
    key = tmp_path / "api.key"
    key.write_text(KEY + "\n")
    os.chmod(key, 0o644)
    with pytest.raises(SystemExit, match="chmod 600"):
        _run(hbp, home, monkeypatch, "setup", "gateway", "--code-writer-key-file", str(key),
             "--code-writer-model", MODEL, *common)
    os.chmod(key, 0o600)
    with pytest.raises(SystemExit, match="needs a model and an API key: give --code-writer-model"):
        _run(hbp, home, monkeypatch, "setup", "gateway", "--code-writer-key-file", str(key), *common)
    assert not (home / "code-writer.key").exists()                       # nothing was changed
    with pytest.raises(SystemExit, match="--code-writer-key-file PATH"):
        _run(hbp, home, monkeypatch, "setup", "gateway", "--code-writer-model", MODEL, *common)
    capsys.readouterr()
    assert _run(hbp, home, monkeypatch, "setup", "gateway", "--code-writer-key-file", str(key), "--code-writer-model",
                MODEL, "--code-writer-requests", "5", *common) == 0
    out = capsys.readouterr().out
    assert "costs at most $2.20 at $4 / $20 per million" in out and KEY not in out
    copied = home / "code-writer.key"
    assert copied.read_text().strip() == KEY and stat.S_IMODE(copied.stat().st_mode) == 0o600
    cfg = hbp.load(home)
    assert hbp.code_writer_on(cfg) and "code-writer" in hbp.role_profiles(cfg)
    assert "compose.code-writer.yaml" in [p.name for p in hbp.compose_files(cfg)]
    rendered = (home / "code-writer.toml").read_text()
    assert f'model = "{MODEL}"' in rendered and KEY not in rendered and 'listen_from = ["192.168.1.10"]' in rendered
    assert KEY not in (home / "hbp.json").read_text() and KEY not in (home / "compose.env").read_text()
    # Its budget, and its prices for the cost; then off again, the key gone.
    assert _run(hbp, home, monkeypatch, "setup", "gateway", "--code-writer-output-tokens", "30000",
                "--code-writer-prices", "2,10", *common) == 0
    assert "code-writer" in hbp.role_profiles(hbp.load(home))
    assert "output_tokens = 30000" in (home / "code-writer.toml").read_text()
    assert _run(hbp, home, monkeypatch, "setup", "gateway", "--no-code-writer", *common) == 0
    assert not copied.exists() and not (home / "code-writer.toml").exists()
    assert "code-writer" not in hbp.role_profiles(hbp.load(home))
    # Not on a machine without the gateway.
    with pytest.raises(SystemExit, match="beside its computer's gateway"):
        _run(hbp, tmp_path / "spark", monkeypatch, "setup", "spark", "--owner-name", "Kari", "--world", "worldpc",
             "--anchors", "", "--gateway", "gpupc", "--code-writer-model", MODEL, *common[:-2])


def test_the_spark_learns_of_the_code_writer_over_the_paired_link_and_its_night_is_given_the_relay():
    hbp = _hbp()
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], nets=hbp.choose_nets([]))
    cfg["spark"].update(gateway="gpupc", world="worldpc")
    assert hbp.gateway_mode(cfg) == "relay" and hbp.code_relay_on(cfg)
    assert f"--code-writer {hbp.CODE_SOCKET}" in hbp.life_env(cfg)["LIFE_ARGS"]
    assert "code-relay" in hbp.role_profiles(cfg) and "code-writer" not in hbp.role_profiles(cfg)
    cfg["spark"]["gateway"] = ""
    assert not hbp.code_relay_on(cfg) and "--code-writer" not in hbp.life_env(cfg)["LIFE_ARGS"]


def test_check_shows_the_code_writer_configured_reachable_and_its_key_only_when_asked(tmp_path, monkeypatch):
    hbp = _hbp()
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], nets=hbp.choose_nets([]))
    cfg["spark"].update(gateway="gpupc", world="worldpc")
    home = tmp_path / "hbp"
    hbp.render(cfg, home)
    asked = []
    relay = {"State": {"Running": True}, "Config": {"User": "10006:10006"}, "HostConfig": {},
             "NetworkSettings": {"Networks": {"hbp_relay": {}}},
             "Mounts": [{"Destination": "/run/hbp-code", "Name": "hbp_code-sock", "RW": True}]}
    status = {"reachable": True, "configured": True, "model": MODEL, "window": "01:00-05:00 Europe/Oslo",
              "budget": {"requests": 5, "input_tokens": 250000, "output_tokens": 60000},
              "prices": {"input": 4.0, "output": 20.0}}

    def exec_in(cfg, home, docker, service, command):
        asked.append(command)
        out = {**status, "key": {"accepted": True, "reason": f"the key was accepted and {MODEL} answered"}} \
            if "--key" in command else status
        return subprocess.CompletedProcess(command, 0, json.dumps(out), "")

    monkeypatch.setattr(hbp, "inspect", lambda docker, cfg, home, service: relay if service == "code-relay" else None)
    monkeypatch.setattr(hbp, "exec_in", exec_in)
    docker = hbp.Docker(dry=True)
    monkeypatch.setattr(docker, "output", lambda command, check=True: json.dumps([{"Internal": True}]))
    report = hbp.Report()
    hbp.check_code_relay(cfg, home, docker, report)
    found = {name: (state, detail) for name, state, detail in report.rows}
    assert found["code relay"][0] == "ok" and found["code writer: reachable"][0] == "ok"
    assert found["code writer: configured"][0] == "ok" and MODEL in found["code writer: configured"][1]
    assert "costs at most $2.20" in found["code writer: a night at the cap"][1]
    assert "code writer: the key accepted" not in found and not [c for c in asked if "--key" in c]
    report = hbp.Report()
    hbp.check_code_relay(cfg, home, docker, report, key=True)
    found = {name: (state, detail) for name, state, detail in report.rows}
    assert found["code writer: the key accepted"][0] == "ok"
    assert len([c for c in asked if "--key" in c]) == 1
