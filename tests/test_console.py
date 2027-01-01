"""The owner's console (brain/console): the manager does only what its allow-list says, for the
owner alone, from the home network alone, after a confirmation, and keeps a record of it.

Here: the allow-list (every other action and argument refused); the two steps (a proposal, then its
confirmation, once, with the typed word where one is asked); the manager's checks (the console
token, the home network through the door, home-network names, its own origin, JSON of a bounded
size); every action logged and written to the record as the owner's; the placement plan written
and read back, its moves checked by brain/machines.py's rules; the door's rule for the console;
the JSON each section reads; and the page's own files loading nothing from anywhere else.
"""

from __future__ import annotations

import contextlib
import http.client
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
STATIC = REPO / "brain" / "console" / "static"
TOKEN = "t" * 32

from brain.console import actions as A  # noqa: E402
from brain.console import manager as M  # noqa: E402
from brain.console import nights as N  # noqa: E402
from brain import placement as P  # noqa: E402
from brain.console import preview as V  # noqa: E402
from brain.console import views  # noqa: E402
from brain.console.demo import DemoBackend, owner_set, spark_set  # noqa: E402


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


hbp = _load("hbp_console_cli", REPO / "hbp")


# ------------------------------------------------------------------ the allow-list
def test_only_the_allowed_actions_are_taken_and_their_arguments_are_checked():
    assert set(A.ACTIONS) == {"place", "move", "place_auto", "fit_apply", "grow", "trip_out", "trip_home",
                              "backup_now", "changes_approve", "changes_undo", "add_machine", "night_teacher",
                              "main", "remove_machine", "restore", "start", "backup_folder_now", "backup_nightly",
                              "backup_folder", "resume", "enrol", "participant_add", "participant_consent",
                              "participant_handover", "participant_withdraw", "visitors", "fit_measure",
                              "world_settings", "world_fresh", "code_writer", "anchors", "life_embodied", "update",
                              "stop"}
    assert A.command("night_teacher", {"machine": "xeon", "card": 1})[2] == ["place", "night-teacher", "xeon:1", "--yes"]
    assert A.command("night_teacher", {"machine": "off"})[2] == ["place", "night-teacher", "off", "--yes"]
    for name in ("up", "down", "compose", "as-life", "owner", "rm -rf /", "", None, 7, ["place"]):
        with pytest.raises(A.Refused, match="does not do"):
            A.command(name, {})
    action, args, words = A.command("place", {"role": "senses", "machine": "xeon", "card": 1})
    assert words == ["place", "senses", "xeon:1", "--yes"]
    assert A.command("place", {"role": "people", "machine": "xeon", "card": None})[2] == ["place", "people", "xeon:cpu",
                                                                                          "--yes"]
    assert A.command("place", {"role": "brain", "machine": "xeon", "card": 0, "mode": "offload"})[2][-3:] == \
        ["--mode", "offload", "--yes"]
    refused = [("place", {"role": "life", "machine": "xeon"}),                    # not a part (the brain is)
               ("place", {"role": "senses", "machine": "xeon;reboot"}),           # not a name
               ("place", {"role": "senses", "machine": "-rf"}),                   # an option, not a name
               ("place", {"role": "senses", "machine": "xeon", "card": 99}),     # no such card index
               ("place", {"role": "senses", "machine": "xeon", "card": "1"}),    # a number, not text
               ("place", {"role": "senses", "machine": "xeon", "card": True}),
               ("place", {"role": "senses", "machine": "xeon", "extra": "--force"}),
               ("place", {"role": "brain", "machine": "xeon", "mode": "gpu"}),
               ("trip_out", {"host": "me@rented", "days": 3}),                   # days are an infancy's
               ("trip_out", {"host": "me@rented", "infancy": True, "days": 40}),
               ("trip_out", {"host": "me@rented; curl evil"}), ("trip_out", {"host": "-oProxyCommand=x"}),
               ("trip_out", {"host": "me@rented", "hours": 0}), ("trip_out", {"host": "me@rented", "hours": "72"}),
               ("trip_out", {"host": "me@rented", "until": "tomorrow"}),
               ("trip_out", {"host": "me@rented", "include_all_biometrics": True}),
               ("trip_home", {"force": True}), ("trip_home", {"now": True}),
               ("changes_approve", {"id": "../../etc"}), ("changes_undo", {}),
               ("fit_apply", {"preset": "Spark Max"}), ("grow", {"per_night": 100}),
               ("add_machine", {"name": "new pc"}), ("add_machine", {"name": "laptop", "roles": ["life"]}),
               ("add_machine", {"name": "laptop", "roles": ["asr", "asr"]}),
               ("add_machine", {"name": "laptop", "card": "64gb"}), ("backup_now", {"dir": "/tmp"}),
               ("place", "senses"), ("place", ["senses", "xeon"])]
    for name, given in refused:
        with pytest.raises(A.Refused):
            A.command(name, given)
    assert A.command("trip_out", {"host": "me@rented", "hours": 72})[2] == ["trip", "out", "--host", "me@rented",
                                                                            "--hours", "72"]
    assert A.command("trip_out", {"host": "me@rented", "infancy": True, "days": 3})[2] == \
        ["trip", "out", "--host", "me@rented", "--infancy", "--days", "3"]
    assert A.command("add_machine", {"name": "laptop", "roles": ["encoders", "asr"], "card": "8gb-pascal"})[2] == \
        ["add", "laptop", "--roles", "encoders,asr", "--card", "8gb-pascal"]
    # Every word of every command comes from the rules: none starts a shell, none is an option a value sneaked in.
    for name, action in A.ACTIONS.items():
        for described in A.describe():
            if described["name"] == name:
                assert set(described["args"]) == set(action.args)


def test_an_action_needs_its_proposal_once_and_the_typed_word_where_one_is_asked():
    now = [1000.0]
    waiting = A.Proposals(clock=lambda: now[0])
    with pytest.raises(A.Refused, match="nothing waits"):
        waiting.take("0" * 32)
    quiet = waiting.add("place", {"role": "senses", "machine": "xeon", "card": 1})
    assert quiet.typed == "" and quiet.public()["command"] == "./hbp place senses xeon:1 --yes"
    assert waiting.take(quiet.id).id == quiet.id
    with pytest.raises(A.Refused, match="nothing waits"):                       # once
        waiting.take(quiet.id)
    away = waiting.add("trip_out", {"host": "me@rented"})
    assert away.typed == "send it away"
    assert waiting.add("trip_out", {"host": "me@rented", "infancy": True}).typed == "grow up there"
    with pytest.raises(A.Refused, match="type 'send it away'"):
        waiting.take(away.id, "yes")
    assert waiting.take(away.id, "send it away").action == "trip_out"
    world = waiting.add("place", {"role": "world", "machine": "laptop", "card": 0})
    assert world.typed == "laptop"                                               # a stateful part: the machine typed
    late = waiting.add("changes_undo", {"id": "c-1"})
    now[0] += A.CONFIRM_SECONDS + 1
    with pytest.raises(A.Refused, match="expired"):
        waiting.take(late.id, "c-1")
    assert set(A.needs_typed(list(A.ACTIONS))) == {"place", "move", "trip_out", "trip_home", "changes_approve",
                                                   "changes_undo", "main", "remove_machine", "restore", "resume",
                                                   "enrol", "participant_add", "participant_consent",
                                                   "participant_withdraw", "world_fresh", "code_writer", "update",
                                                   "stop"}
    assert waiting.add("move", {"role": "brain", "machine": "laptop", "card": 0}).public()["command"] == \
        "./hbp move brain laptop:0 --yes"
    with pytest.raises(A.Refused):
        waiting.add("move", {"role": "senses", "machine": "laptop"})            # only what keeps a life moves so


# ------------------------------------------------------------------ the manager, over HTTP
class Fake(DemoBackend):
    """The demonstration's backend, counting what it is asked to run and record."""

    def __init__(self, away: bool = False):
        super().__init__("owner", pace=0.0)
        self.ran, self.recorded, self.is_away = [], [], away

    def run(self, words, line):
        self.ran.append(list(words))
        line("ran")
        return 0

    def record(self, step, proposal, outcome=None):
        self.recorded.append((step, proposal.action, outcome))
        return ""

    def away(self):
        return self.is_away


@pytest.fixture
def served(tmp_path):
    backend = Fake()
    manager = M.Manager(backend, TOKEN, A.Log(tmp_path / "console"))
    server = M.serve(manager, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], manager, backend, tmp_path
    server.shutdown()
    server.server_close()


def _ask(port, method, path, body=None, token=TOKEN, headers=None, raw=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    sent = {"Host": f"127.0.0.1:{port}"}
    if token:
        sent["Authorization"] = f"Bearer {token}"
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    if data is not None:
        sent["Content-Type"] = "application/json"
    sent.update(headers or {})
    connection.request(method, path, body=data, headers=sent)
    answer = connection.getresponse()
    text = answer.read()
    try:
        value = json.loads(text)
    except ValueError:
        value = text.decode("utf-8", errors="replace")
    return answer.status, value, dict(answer.getheaders())


def test_the_manager_answers_the_owner_alone_from_the_home_network_through_the_door(served, monkeypatch):
    port, _, _, _ = served
    monkeypatch.setenv("HBP_NOT_HOME", "172.18.0.0/16,10.231.0.0/16")
    monkeypatch.delenv("HBP_HOME_NAMES", raising=False)
    # The page's own files hold no data: no token needed, and its policy says what it may load and frame.
    code, page, headers = _ask(port, "GET", "/", token="")
    assert code == 200 and "console.js" in page
    policy = headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "script-src 'self'" in policy and "connect-src 'self'" in policy
    assert f"frame-src http://127.0.0.1:{M.LIFE_PORT}" in policy and "frame-ancestors 'none'" in policy
    assert headers["Cache-Control"] == "no-store" and headers["X-Frame-Options"] == "DENY"
    for path in ("/api/info", "/api/machines", "/api/page-token", "/api/log", "/api/scale"):
        assert _ask(port, "GET", path, token="")[0] == 401
        assert _ask(port, "GET", path, token="0" * 32)[0] == 401
    assert _ask(port, "POST", "/api/propose", {"action": "grow", "args": {}}, token="")[0] == 401
    assert _ask(port, "GET", "/api/info")[0] == 200
    # The client's address is the one the door gives: off the home network, or in Docker's own, refused.
    for outside in ("8.8.8.8", "172.18.0.5", "10.231.1.10", "not-an-address"):
        assert _ask(port, "GET", "/api/info", headers={"X-Forwarded-For": outside})[0] == 403, outside
    assert _ask(port, "GET", "/", token="", headers={"X-Forwarded-For": "203.0.113.9"})[0] == 403
    assert _ask(port, "GET", "/api/info", headers={"X-Forwarded-For": "192.168.1.20"})[0] == 200
    # An internet name in Host (DNS rebinding), a page of another origin.
    assert _ask(port, "GET", "/api/info", headers={"Host": "console.attacker.net"})[0] == 403
    assert _ask(port, "GET", "/api/info", headers={"Origin": "http://evil.lan:8070"})[0] == 403
    assert _ask(port, "GET", "/api/info", headers={"Origin": "null"})[0] == 403
    # Changes: JSON only, of a bounded size; no other method.
    assert _ask(port, "POST", "/api/propose", raw=b"action=grow", headers={"Content-Type": "text/plain"})[0] == 415
    big = json.dumps({"action": "grow", "pad": "x" * (M.MAX_BODY + 10)}).encode()
    assert _ask(port, "POST", "/api/propose", raw=big)[0] == 413
    assert _ask(port, "PUT", "/api/propose", {"action": "grow"})[0] == 405
    assert _ask(port, "POST", "/api/run", {"command": "./hbp down"})[0] == 404
    assert _ask(port, "GET", "/api/../../etc/passwd")[0] in (403, 404)


def test_the_manager_refuses_any_peer_but_the_door_and_any_address_but_loopback(tmp_path):
    headers = {"Host": "spark:8070"}
    assert M.refusal("192.168.1.20", headers, ("127.0.0.1",)) == "the console answers through the door only"
    assert M.refusal("127.0.0.1", headers, ("127.0.0.1",)) is None
    with pytest.raises(SystemExit, match="loopback"):
        M.serve(M.Manager(Fake(), TOKEN, A.Log(tmp_path)), host="0.0.0.0", port=0)


def test_an_action_runs_only_after_its_confirmation_and_is_logged_and_recorded(served):
    port, manager, backend, tmp_path = served
    code, said, _ = _ask(port, "POST", "/api/confirm", {"id": "0" * 32})
    assert code == 400 and "nothing waits" in said["error"] and not backend.ran
    code, said, _ = _ask(port, "POST", "/api/propose", {"action": "up", "args": {}})
    assert code == 400 and "does not do" in said["error"]
    code, proposal, _ = _ask(port, "POST", "/api/propose", {"action": "grow", "args": {"per_night": 1}})
    assert code == 200 and proposal["command"] == "./hbp grow --per-night 1" and not backend.ran
    code, job, _ = _ask(port, "POST", "/api/confirm", {"id": proposal["id"]})
    assert code == 200 and job["action"] == "grow"
    for _ in range(200):
        if manager.job.ended:
            break
        time.sleep(0.02)
    assert backend.ran == [["grow", "--per-night", "1"]]
    for _ in range(100):                                          # the outcome is recorded after the run
        if len(backend.recorded) == 2:
            break
        time.sleep(0.02)
    assert [(s, a) for s, a, _ in backend.recorded] == [("asked", "grow"), ("done", "grow")]
    assert backend.recorded[1][2]["ok"] is True
    steps = [line["step"] for line in manager.log.last()]
    assert steps[0] == "refused" and steps[2:5] == ["proposed", "confirmed", "recorded"] and "done" in steps
    log = tmp_path / "console" / "actions.jsonl"
    assert stat.S_IMODE(log.stat().st_mode) == 0o600 and stat.S_IMODE(log.parent.stat().st_mode) == 0o700
    status, job, _ = _ask(port, "GET", f"/api/job?id={proposal['id']}")
    assert job["ok"] is True and job["lines"] == ["ran"] and job["recorded"][0].startswith("asked: in the record")
    # A move is proposed with its preview, and one that cannot be is refused before anything waits.
    code, said, _ = _ask(port, "POST", "/api/propose", {"action": "place", "args": {"role": "teacher",
                                                                                    "machine": "xeon", "card": 0}})
    assert code == 400 and "Turing" in said["error"]
    code, proposal, _ = _ask(port, "POST", "/api/propose", {"action": "place", "args": {"role": "brain", "machine": "xeon",
                                                                                         "card": None}})
    on_cpu = proposal["preview"]["speed"]
    assert code == 200 and proposal["preview"]["to"]["mode"] == "cpu" and on_cpu["moment"] > 1 and not on_cpu["real_time"]
    assert on_cpu["budget"] == 0.2 and on_cpu["learning"]["night"] > 0 and on_cpu["how"].startswith("estimated")
    refused = [line for line in manager.log.last() if line["step"] == "refused"]
    assert refused and refused[-1]["action"] == "place"


def test_while_the_life_is_away_its_record_is_not_written_here(tmp_path):
    backend = Fake(away=True)
    manager = M.Manager(backend, TOKEN, A.Log(tmp_path))
    proposal = manager.propose({"action": "trip_home", "args": {}})
    manager.confirm({"id": proposal["id"], "typed": "bring it home"})
    for _ in range(200):
        if manager.job.ended and len(manager.job.recorded) == 2:
            break
        time.sleep(0.02)
    assert backend.ran == [["trip", "home"]] and backend.recorded == []
    assert all("away on a trip" in r for r in manager.job.recorded)


def test_one_action_runs_at_a_time(tmp_path):
    release = threading.Event()

    class Slow(Fake):
        def run(self, words, line):
            release.wait(5)
            return 0

    manager = M.Manager(Slow(), TOKEN, A.Log(tmp_path))
    first = manager.propose({"action": "grow", "args": {}})
    second = manager.propose({"action": "backup_now", "args": {}})
    manager.confirm({"id": first["id"]})
    with pytest.raises(A.Refused, match="one action at a time"):
        manager.confirm({"id": second["id"]})
    release.set()


# ------------------------------------------------------------------ what each section reads
def test_the_sections_json_has_the_shapes_the_page_draws(served):
    port, _, _, _ = served
    info = _ask(port, "GET", "/api/info")[1]
    assert info["demo"] is True and info["budget"] == V.BUDGET and {a["name"] for a in info["actions"]} == set(A.ACTIONS)
    # One line on the new machine, the console's own (it joins, sets up, fetches and starts): not two.
    assert info["bootstrap"][-1] == "./hbp add --join CODE --agent AGENTCODE --yes"
    assert not any(line.startswith("./hbp agent join") for line in info["bootstrap"])
    machines = _ask(port, "GET", "/api/machines")[1]
    xeon = next(m for m in machines["machines"] if m["name"] == "xeon")
    assert xeon["here"] and xeon["ram_gb"] == 128.0 and [c["name"] for c in xeon["cards"]] == ["GeForce GTX 1080",
                                                                                              "GeForce GTX 1070"]
    gtx = xeon["cards"][0]
    assert gtx["capability"] == "6.1" and gtx["architecture"] == "Pascal" and gtx["image"] == "pascal"
    assert gtx["roles"] == ["brain"] and gtx["parts_gb"][0]["role"] == "brain" and gtx["usable_gb"] > 7
    assert {b["role"] for b in machines["blocks"]} == {"brain", "world", "asr", "people", "advisor", "gateway", "senses"}
    assert "advisor" in xeon["cpu_roles"] and any(p["role"] == "advisor" and p["gb"] == 22.4 for p in xeon["cpu_parts_gb"])
    assert [u["role"] for u in machines["unplaced"]] == ["teacher"] and "Turing" in machines["unplaced"][0]["why"]
    scale = _ask(port, "GET", "/api/scale?with=xeon%3Dcpu%3A256gb%2B1080%2B1070%3A12x2.7avx")[1]
    assert scale["state"] == "done" and scale["result"]["sizes"]["recommended"] == "small-donor"
    row = scale["result"]["sizes"]["rows"][0]
    assert {"preset", "day_gb", "night_gb", "device_gb", "fits", "lives", "night", "speed"} <= set(row)
    learned = scale["result"]["sizes"]["learning"][0]["paths"][0]
    assert {"day", "infancy", "night", "moment", "how", "label"} <= set(learned)
    assert _ask(port, "GET", "/api/scale?with=" + "a" * 200)[0] == 400
    assert _ask(port, "GET", "/api/scale?with=x%3Bdown")[0] == 400
    nights = _ask(port, "GET", "/api/nights")[1]
    assert nights["night"]["phases"][0]["phase"] == "diary" and nights["night"]["rotation"][0]["night"] == 1
    data = _ask(port, "GET", "/api/data")[1]
    assert data["backup"]["last_good"]["night"] == "2026-12-25" and data["disk"]["days_left"] > 30
    assert data["trip"]["away"] is False and data["trip"]["newborn"] is False
    research = _ask(port, "GET", "/api/research")[1]
    assert research["writer"]["head"]["seq"] > 0 and research["research_port"] == M.RESEARCH_PORT
    assert _ask(port, "GET", "/api/page-token")[1]["token"]


def test_a_move_preview_says_what_it_needs_how_fast_it_thinks_and_what_restarts():
    data = owner_set(time.time())
    result, plan = data["fit"], data["status"]["plan"]
    senses = V.preview(result, plan, "senses", "xeon", 1, "")
    assert not senses["allowed"] and "1.7 GB free" in senses["why"]                   # beside the world on the 1070
    world = V.preview(result, plan, "world", "xeon", 0, "")
    assert world["stateful"] and world["restarts"][0]["what"] == "restarts on card 0"
    brain = V.preview(result, plan, "brain", "xeon", None, "")
    assert brain["allowed"] and brain["to"]["mode"] == "cpu" and brain["speed"]["rank"] == 3
    assert [p["mode"] for p in brain["preferred"]] == ["resident", "offload", "cpu"]
    assert "Ampere" in brain["preferred"][0]["why"] and not brain["preferred"][1]["why"]
    # The moment against a tick of the world: 0.2 s is real time; the CPU alone is slower than offload.
    offload, cpu = brain["preferred"][1]["speed"], brain["preferred"][2]["speed"]
    assert V.BUDGET == 0.2 and offload["budget"] == 0.2 and offload["moment"] < cpu["moment"]
    assert cpu["slowdown"] == round(cpu["moment"] / 0.2, 1) and not cpu["real_time"]
    assert brain["memory"]["on"] == "xeon's RAM" and brain["memory"]["fits"]
    resident = V.preview(result, plan, "brain", "xeon", 0, "resident")
    assert not resident["allowed"] and "Ampere" in resident["why"]
    teacher = V.preview(result, plan, "teacher", "laptop", 0, "")
    assert not teacher["allowed"] and teacher["memory"]["need_gb"] > teacher["memory"]["usable_gb"]
    spark = spark_set(time.time())
    on_spark = V.preview(spark["fit"], spark["status"]["plan"], "teacher", "spark", 0, "")
    assert not on_spark["allowed"] and "Spark holds only what is trained" in on_spark["why"]


def test_a_move_preview_counts_the_senses_where_the_plan_puts_them():
    """The brain's moment counts its senses' encoders where the plan has them, not where fit placed them:
    moving them from the laptop's 2060 to the Xeon's CPU adds most of a second, and their sight and
    sound come after their deadline; on the brain's own 1080 the same card does both in turn."""
    data = owner_set(time.time())
    result, plan = data["fit"], data["status"]["plan"]
    brain = result["sizes"]["brain"]
    brain["speed"].update(brain_moment=brain["speed"]["moment"],
                          senses={"sites": {"vision": "other", "hearing": "other"}, "vision": "facebook/dinov2-base",
                                  "image_size": 448, "frames": 8})
    to_cpu = V.preview(result, plan, "senses", "xeon", None, "")
    before, after = to_cpu["senses_speed"]["before"], to_cpu["senses_speed"]["after"]
    assert before["senses"]["sites"]["vision"] == "other" and after["senses"]["sites"]["vision"] == "cpu"
    assert after["moment"] > before["moment"] + 0.5 and after["senses"]["late"] and not before["senses"]["late"]
    assert before["moment"] == pytest.approx(brain["speed"]["moment"] + before["senses"]["adds"], abs=1e-3)
    beside = V.preview(result, plan, "senses", "xeon", 0, "")["senses_speed"]["after"]
    assert beside["senses"]["sites"]["vision"] == "brain_card" and beside["senses"]["precision"]["vision"] == "fp32"
    assert before["moment"] < beside["moment"] < after["moment"]
    held = V.preview(result, plan, "brain", "xeon", None, "")
    assert held["speed"]["senses"]["sites"]["vision"] == "other"
    assert all(p["speed"].get("senses") for p in held["preferred"] if p["speed"]["moment"] is not None)


# ------------------------------------------------------------------ the placement plan
def _machines():
    data = owner_set(time.time())
    return {m["name"]: m for m in data["fit"]["machines"]}, data


def test_the_placement_plan_is_written_owner_only_and_read_back_as_written(tmp_path):
    machines, data = _machines()
    plan = P.from_fit({"machines": list(machines.values()), "placement": data["fit"]["placement"]}, "spark-donor")
    assert plan["brain"] == {"machine": "xeon", "mode": "offload", "card": "0", "image": "pascal"}
    assert plan["roles"]["world"] == {"machine": "xeon", "card": "1", "image": "pascal"}
    assert plan["roles"]["asr"] == {"machine": "xeon", "card": "cpu"} and plan["roles"]["teacher"] is None
    assert plan["pace"] == "lockstep" and plan["preset"] == "spark-donor"
    file = P.save(tmp_path, plan, by="a test")
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    again = P.load(tmp_path, strict=True)
    assert again["roles"] == plan["roles"] and again["by"] == "a test" and again["version"] == P.VERSION
    moved = P.assign(again, "senses", machines["xeon"], 1)
    assert again["roles"]["senses"]["machine"] == "laptop"                    # the plan given is not changed
    assert moved["roles"]["senses"] == {"machine": "xeon", "card": "1", "image": "pascal"}
    changes = P.changes(again, moved)
    assert changes == [{"part": "senses", "from": {"machine": "laptop", "card": "0"}, "to": {"machine": "xeon", "card": "1"}}]
    assert P.machines_touched(changes) == ["laptop", "xeon"]
    assert P.assignment(moved, "xeon")["roles"]["senses"] == {"card": "1", "image": "pascal"}
    overlay = P.cards_overlay(moved, {"xeon"}, "pascal")["services"]
    assert overlay["life"]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["0"]
    assert overlay["features"]["image"] == "hbp:pascal" and overlay["asr"] == {"environment": {"HBP_DEVICE": "cpu"}}
    assert P.cards_overlay(moved, {"elsewhere"}, "gpu") is None
    on_cpu = P.assign(moved, "brain", machines["xeon"], None)
    assert on_cpu["brain"] == {"machine": "xeon", "card": "cpu", "mode": "cpu"} and on_cpu["pace"] == "lockstep"
    (tmp_path / P.FILE).write_text('{"version": 1, "roles": {"world": {"machine": "x; rm", "card": "0"}}}')
    with pytest.raises(P.PlanError, match="not a placement plan"):
        P.load(tmp_path, strict=True)
    (tmp_path / P.FILE).write_text("{not json")
    with pytest.raises(P.PlanError, match="cannot be read"):
        P.load(tmp_path, strict=True)
    assert P.load(tmp_path) == {} and P.load(tmp_path / "none") == {}


def test_a_move_the_cards_cannot_run_is_refused_with_the_reason():
    machines, data = _machines()
    plan = data["status"]["plan"]
    with pytest.raises(P.PlanError, match="Turing or newer"):
        P.assign(plan, "teacher", machines["xeon"], 0)                     # a GTX 1080 is Pascal
    with pytest.raises(P.PlanError, match="needs no card"):
        P.assign(plan, "gateway", machines["xeon"], 0)
    with pytest.raises(P.PlanError, match="Ampere"):
        P.assign(plan, "brain", machines["xeon"], 0, "resident")
    with pytest.raises(P.PlanError, match="has cards 0 to 1"):
        P.assign(plan, "senses", machines["xeon"], 2)
    with pytest.raises(P.PlanError, match="only the brain has a mode"):
        P.assign(plan, "senses", machines["xeon"], 1, "offload")
    assert P.assign(plan, "brain", machines["xeon"], 0)["brain"]["mode"] == "offload"   # resident cannot be: offload
    assert P.assign(plan, "teacher", machines["laptop"], 0)["roles"]["teacher"] == {"machine": "laptop", "card": "0",
                                                                                   "image": "gpu"}
    assert P.parse_target("laptop:0") == ("laptop", 0) and P.parse_target("xeon:cpu") == ("xeon", None)
    for bad in ("x;y:0", "laptop:-1", "laptop:99", ":0", "laptop:one"):
        with pytest.raises(P.PlanError):
            P.parse_target(bad)


def test_hbp_place_saves_the_plan_and_refuses_moving_the_life_without_its_data(tmp_path, monkeypatch):
    spark = {m["name"]: m for m in spark_set(time.time())["fit"]["machines"]}
    fit = hbp.fit_module()
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], variant="gpu", nets=hbp.choose_nets([]))
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    hbp.save(cfg, tmp_path / "hbp")
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    monkeypatch.setattr(hbp, "fit_here", lambda f: fit.Machine.from_dict(spark["spark"]))
    others = [fit.Machine.from_dict(spark[name]) for name in ("gpupc", "worldpc")]
    monkeypatch.setattr(hbp, "fit_enrolled", lambda cfg, home, docker, f: others)
    with contextlib.redirect_stdout(io.StringIO()):
        assert hbp.main(["--dry-run", "place", "--auto", "--yes", "--no-apply"]) == 0
    plan = P.load(tmp_path / "hbp")
    assert plan["by"] == "./hbp place --auto" and plan["roles"]["senses"] == {"machine": "gpupc"}     # its card's plan
    assert plan["brain"] == {"machine": "spark", "card": "0", "mode": "resident", "image": "gpu"}
    with contextlib.redirect_stdout(io.StringIO()):
        assert hbp.main(["--dry-run", "place", "asr", "worldpc:cpu", "--yes", "--no-apply"]) == 0
    assert P.load(tmp_path / "hbp")["roles"]["asr"] == {"machine": "worldpc", "card": "cpu"}
    with pytest.raises(SystemExit, match="Spark holds only what is trained"):
        hbp.main(["--dry-run", "place", "teacher", "spark:0", "--yes", "--no-apply"])
    with pytest.raises(SystemExit, match="needs no card"):
        hbp.main(["--dry-run", "place", "gateway", "gpupc:0", "--yes", "--no-apply"])
    with pytest.raises(SystemExit, match="./hbp move brain gpupc:0"):
        hbp.main(["--dry-run", "place", "brain", "gpupc:0", "--yes", "--no-apply"])
    with pytest.raises(SystemExit, match="no machine called"):
        hbp.main(["--dry-run", "place", "senses", "ghost:0", "--yes", "--no-apply"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert hbp.main(["--dry-run", "place", "--json"]) == 0
    assert json.loads(out.getvalue())["plan"]["roles"]["asr"]["machine"] == "worldpc"


def test_hbp_place_pins_this_machines_parts_to_their_cards_through_the_one_plan(tmp_path, monkeypatch):
    owner = {m["name"]: m for m in owner_set(time.time())["fit"]["machines"]}
    fit = hbp.fit_module()
    cfg = hbp.defaults()
    cfg.update(roles=["spark", "world", "gpu"], variant="gpu", nets=hbp.choose_nets([]))
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    cfg["spark"]["address"] = "xeon"
    hbp.save(cfg, tmp_path / "hbp")
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    monkeypatch.setattr(hbp, "fit_here", lambda f: fit.Machine.from_dict(owner["xeon"]))
    monkeypatch.setattr(hbp, "fit_enrolled", lambda cfg, home, docker, f: [fit.Machine.from_dict(owner["laptop"])])
    with contextlib.redirect_stdout(io.StringIO()):
        assert hbp.main(["--dry-run", "place", "--auto", "--yes", "--no-apply"]) == 0
    plan = P.load(tmp_path / "hbp", strict=True)
    assert plan["brain"]["mode"] == "offload" and plan["brain"]["cards"] == ["0", "1"] and plan["pace"] == "lockstep"
    # ./hbp up's own reading of the same file: the life on both cards, the world on the 1070, asr on the CPU.
    cards = json.loads((tmp_path / "hbp" / P.CARDS_FILE).read_text().split("\n", 1)[1])["services"]
    assert cards["life"]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["0", "1"]
    assert cards["world"]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["1"]
    assert cards["asr"] == {"environment": {"HBP_DEVICE": "cpu"}} and "features" not in cards   # the senses: laptop
    with contextlib.redirect_stdout(io.StringIO()):
        assert hbp.main(["--dry-run", "place", "brain", "xeon:cpu", "--mode", "cpu", "--yes", "--no-apply"]) == 0
    moved = P.load(tmp_path / "hbp", strict=True)
    assert moved["brain"] == {"machine": "xeon", "card": "cpu", "mode": "cpu"} and moved["by"] == "./hbp place"
    cards = json.loads((tmp_path / "hbp" / P.CARDS_FILE).read_text().split("\n", 1)[1])["services"]
    assert "life" not in cards and cards["world"]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["1"]


def test_a_newborn_can_be_sent_to_grow_up_on_a_rented_gpu():
    newborn = views.data_view(DemoBackend("owner", newborn=True).status(), time.time())
    assert newborn["trip"]["newborn"] is True and newborn["trip"]["away"] is False
    grown = views.data_view(DemoBackend("owner").status(), time.time())
    assert grown["trip"]["newborn"] is False
    action, checked, words = A.command("trip_out", {"host": "me@rented-gpu", "infancy": True, "days": 3})
    assert words == ["trip", "out", "--host", "me@rented-gpu", "--infancy", "--days", "3"]
    assert action.typed(checked) == "grow up there" and action.long


def test_the_door_lets_the_home_network_reach_the_console_and_the_manager_on_loopback_alone():
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], variant="gpu", nets=hbp.choose_nets([]))
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    cfg["spark"].update(world="worldpc", anchors="nas.lan", address="spark")
    conf = hbp.door_conf(cfg, ["172.18.0.0/16"])
    server = conf[conf.index("The owner's console"):]
    server = server[:server.index("\n  }\n") + 4]
    assert f"listen 0.0.0.0:{M.PORT} ssl;" in server and f"proxy_pass http://127.0.0.1:{M.UPSTREAM};" in server
    assert "ssl_certificate_key /etc/hbp/tls/key.pem;" in server and "proxy_set_header X-Forwarded-Proto https;" in server
    assert "deny 172.18.0.0/16;" in server and "allow 192.168.0.0/16;" in server and "deny all;" in server
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in server
    assert server.index("deny 172.18.0.0/16;") < server.index("allow 192.168.0.0/16;")
    cfg["console"] = False
    assert "The owner's console" not in hbp.door_conf(cfg, [])


def test_the_console_token_is_the_owners_alone_and_never_the_page_token(tmp_path):
    token = M.ensure_token(tmp_path)
    file = tmp_path / M.TOKEN_FILE
    assert len(token) == 32 and stat.S_IMODE(file.stat().st_mode) == 0o600 and M.ensure_token(tmp_path) == token
    os.chmod(file, 0o644)
    with pytest.raises(SystemExit, match="may be read by others"):
        M.ensure_token(tmp_path)
    # No container is given it: the compose file never names it.
    assert M.TOKEN_FILE not in (REPO / "deploy" / "compose.yaml").read_text()


def test_hbp_status_json_lists_the_machines_the_plan_and_the_disk(tmp_path, monkeypatch):
    machines, _ = _machines()
    fit = hbp.fit_module()
    home = tmp_path / "hbp"
    cfg = hbp.defaults()
    cfg.update(roles=["all"], variant="gpu", nets=hbp.choose_nets([]))
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    hbp.save(cfg, home)
    monkeypatch.setenv("HBP_HOME", str(home))
    monkeypatch.setattr(hbp, "fit_here", lambda f: fit.Machine.from_dict(machines["xeon"]))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert hbp.main(["--dry-run", "status", "--json"]) == 0
    status = json.loads(out.getvalue().strip().splitlines()[-1])
    assert status["schema"] == "hbp-status/1" and status["this"]["name"] == "xeon"
    assert {"cpu", "ram_gib", "cards"} <= set(status["this"]["load"])
    assert [m["name"] for m in status["fit_machines"]] == ["xeon"] and "core" in status["fit_placement"]
    assert status["fit_machines"][0]["cpu"]["cores"] > 0
    assert status["plan"] is None and "total" in status["disk"]
    view = views.machines_view(status)
    assert view["machines"][0]["here"] and view["plan"]["saved"] is False


# ------------------------------------------------------------------ the record, the night
def test_a_console_step_goes_to_the_record_as_the_owners_row(tmp_path):
    from brain.console import record
    from brain.research.recorder import Recorder

    socket_path = tmp_path / "w.sock"
    if len(os.fsencode(str(socket_path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    writer = Recorder(tmp_path / "record", socket_path, [], [os.getuid()], log=lambda text: None).start()
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = record.main(["asked", "--socket", str(socket_path), "--who", "owner (console)",
                                "--data", json.dumps({"action": "place", "args": {"role": "senses"}})])
        assert code == 0 and json.loads(out.getvalue())["ok"] is True
        with contextlib.redirect_stdout(io.StringIO()):
            assert record.main(["asked", "--socket", str(socket_path), "--data", "[1, 2]"]) == 2
    finally:
        writer.stop()
    rows = [json.loads(line) for day in (tmp_path / "record" / "days").glob("*.jsonl")
            for line in day.read_text().splitlines()]
    mine = [r for r in rows if r["kind"] == record.KIND]
    assert len(mine) == 1 and mine[0]["data"]["action"] == "place" and mine[0]["data"]["step"] == "asked"


def test_the_last_night_and_the_rotation_ahead_are_read_from_the_record(tmp_path):
    days = tmp_path / "days"
    days.mkdir()
    plan = {"mode": "partial", "layers": [11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5], "total": 16, "start": 11}
    rows = [{"seq": 1, "t": 1.0, "kind": "night", "data": {"phase": "begin"}},
            {"seq": 2, "t": 2.0, "kind": "selfchange", "data": {"id": "c-1", "status": "kept", "reason": "r"}},
            {"seq": 3, "t": 3.0, "kind": "night", "data": {"phase": "report", "kept": True, "plan": plan, "phases": [
                {"phase": "relive", "minutes": 56.0, "summary": "s", "kept": True}]}}]
    (days / "2026-12-26.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{\"cut")
    night = N.last_night(N._rows(tmp_path))
    assert night["phases"][0]["phase"] == "relive" and night["changes"] == [{"id": "c-1", "status": "kept", "reason": "r"}]
    assert night["rotation"][0] == {"night": 1, "layers": [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0]}
    every = {layer for r in night["rotation"][:2] for layer in r["layers"]} | set(plan["layers"])
    assert every == set(range(16))
    assert N.rotation({"mode": "whole", "layers": [0, 1], "total": 2}) == [] and N.last_night([]) == {}


# ------------------------------------------------------------------ the page's own files
def test_the_page_loads_nothing_from_anywhere_else_and_inserts_no_markup():
    for path in STATIC.iterdir():
        text = path.read_text(encoding="utf-8")
        urls = re.findall(r"""(?:https?:)?//[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s"')]*""", text)
        assert all(u == "http://www.w3.org/2000/svg" for u in urls), (path.name, urls)
        assert "@import" not in text and "url(" not in text.replace("URL(", ""), path.name
        assert ".innerHTML" not in text and "insertAdjacentHTML" not in text and "document.write" not in text, path.name
        assert "eval(" not in text and "new Function" not in text, path.name
    html = (STATIC / "index.html").read_text()
    assert re.findall(r'(?:src|href)="([^"#]+)"', html) == ["console.css", "console.js"]
    assert "<script>" not in html and "style=" not in html                       # nothing inline: the policy forbids it


def test_the_pages_script_is_valid():
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("no node to check the script's syntax")
    done = subprocess.run(["node", "--check", str(STATIC / "console.js")], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


def test_pairing_from_the_page_shows_one_line_and_the_machine_then_joins(monkeypatch):
    """Adding a machine works from the console alone, but for one line on the new machine: Pair it prints
    that line (the join code, the agent's code, --yes), and once it has run there the machine is listed with
    its agent connected, so its parts are moved onto it from the page (the demonstration joins by itself)."""
    backend = DemoBackend("owner", pace=0.0)
    said = []
    assert backend.run(A.command("add_machine", {"name": "gamer-a"})[2], said.append) == 0
    joins = [line.strip() for line in said if line.strip().startswith("./hbp add --join")]
    assert len(joins) == 1 and " --agent hbpagent1." in joins[0] and joins[0].endswith(" --yes")
    assert not any("./hbp agent join" in line for line in said)
    assert "gamer-a" not in {m["name"] for m in views.machines_view(backend.status())["machines"]}
    monkeypatch.setattr(time, "time", lambda real=time.time: real() + 60)
    joined = next(m for m in views.machines_view(backend.status())["machines"] if m["name"] == "gamer-a")
    assert joined["agent"]["connected"] and joined["cards"][0]["name"] == "GeForce RTX 4070"
    # The page follows it: the Pair dialog's line, a Copy that works on plain http, the wait for its agent.
    page = (STATIC / "console.js").read_text()
    assert 'now.action === "add_machine" && now.ok) joinDialog(now)' in page
    assert "function joinDialog(job)" in page and 'document.execCommand("copy")' in page
    assert 'm.agent.connected' in page.split("function joinDialog(job)")[1].split("function copyText")[0]


# ------------------------------------------------------------------ what the owner did only at a terminal
def _wav(seconds: float, rate: int = 16000) -> bytes:
    """A mono 16-bit WAV of ``seconds`` of quiet."""
    import wave

    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\0\0" * int(seconds * rate))
    return out.getvalue()


def _png(width: int, height: int) -> bytes:
    """A PNG's signature and header (what the upload reads), and an empty image."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(b"\0" * height)) + chunk(b"IEND", b""))


def _jpeg(width: int, height: int) -> bytes:
    """A JPEG's start, a comment and a baseline frame header (what the upload reads)."""
    import struct

    return (b"\xff\xd8" + b"\xff\xfe" + struct.pack(">H", 6) + b"hbp!" + b"\xff\xc0" +
            struct.pack(">HBHH", 11, 8, height, width) + b"\x01\x01\x11\x00" + b"\xff\xd9")


def test_what_the_owner_did_only_at_a_terminal_is_an_action_checked_word_by_word():
    """./hbp resume, enrol, participants, fit --measure, setup world (library, person-runner), the code writer's
    settings, update, down (stop), visitors, the anchors and the embodied measures: each an allow-listed action,
    every argument checked, the ones that cost something confirmed with a typed word."""
    resume = A.command("resume", {"reason": "The welfare review found it calm for two days."})
    assert resume[2] == ["resume", "--reason=The welfare review found it calm for two days.", "--who=owner (console)"]
    assert A.ACTIONS["resume"].typed(resume[1]) == "resume research"
    for reason in ("", "too short", "-oProxy=evil and more words", "a bell\x07 rings in it", "x" * 301):
        with pytest.raises(A.Refused):
            A.command("resume", {"reason": reason})
    assert A.command("resume", {"reason": "two\nlines,   made one"})[1]["reason"] == "two lines, made one"
    assert A.command("participant_add", {"name": "Kari Nilsen", "role": "researcher", "consent_version": "2",
                                         "recorded": ["words", "voice"]})[2] == \
        ["participants", "add", "Kari Nilsen", "--role", "researcher", "--consent-version", "2", "--recorded=words,voice"]
    assert A.ACTIONS["participant_add"].typed({"name": "Kari Nilsen"}) == "Kari Nilsen"
    assert A.command("participant_handover", {"who": "R01"})[2] == ["participants", "handover", "R01", "~/hbp-handover"]
    assert A.command("participant_withdraw", {"who": "R01"})[2] == ["participants", "withdraw", "R01", "--yes"]
    assert A.command("fit_measure", {})[2] == ["fit", "--measure"]
    assert A.command("world_settings", {"library": "/srv/media", "people": "on"})[2] == \
        ["setup", "world", "--yes", "--no-build", "--library=/srv/media", "--people"]
    assert A.command("world_settings", {"no_library": True})[2][-1] == "--library="
    assert A.command("code_writer", {"on": True, "model": "test-model", "requests": 4})[2] == \
        ["code-writer", "--on", "--model", "test-model", "--requests", "4"]
    assert A.ACTIONS["code_writer"].typed({"on": True, "model": "test-model"}) == "test-model"
    assert A.ACTIONS["code_writer"].typed({"off": True}) == ""
    assert "key_file" not in A.ACTIONS["code_writer"].args            # the API key: a terminal step, never the page
    assert A.command("code_writer", {"home": "off"})[2] == ["code-writer", "--no-home"]
    assert A.command("anchors", {"host": "nas.lan:2222"})[2] == ["setup", "spark", "--yes", "--no-build", "--anchors",
                                                                "nas.lan:2222"]
    assert A.command("update", {})[2] == ["update"] and A.ACTIONS["update"].typed({}) == "update"
    assert A.command("stop", {})[2] == ["down"] and A.ACTIONS["stop"].typed({}) == "stop everything"
    assert A.command("visitors", {})[2] == ["visitors"] and A.command("life_embodied", {})[2] == ["life", "embodied"]
    refused = [("world_settings", {}), ("world_settings", {"library": "relative/path"}),
               ("world_settings", {"library": "/srv/../etc"}), ("world_settings", {"library": "/a", "no_library": True}),
               ("world_settings", {"people": "maybe"}), ("code_writer", {}), ("code_writer", {"on": True, "off": True}),
               ("code_writer", {"model": "a model; rm"}), ("code_writer", {"requests": 500}),
               ("code_writer", {"key_file": "/home/me/key"}), ("anchors", {"host": "-oProxyCommand=x"}),
               ("participant_add", {"name": "Kari", "role": "owner", "consent_version": "2"}),
               ("participant_add", {"name": "Kari", "role": "guest", "consent_version": "v2"}),
               ("participant_add", {"name": "Kari", "role": "guest", "consent_version": "2", "recorded": ["mind"]}),
               ("participant_withdraw", {"who": "--all"}), ("participant_handover", {"who": "../R01"}),
               ("enrol", {}), ("enrol", {"voice": "/home/me/me.wav"}), ("enrol", {"role": "guest", "voice": "0" * 32}),
               ("update", {"dirty": True}), ("stop", {"volumes": True})]
    for name, given in refused:
        with pytest.raises(A.Refused):
            A.command(name, given)


def test_an_enrolment_takes_its_files_uploaded_checked_and_kept_owner_only(tmp_path):
    """A voice and a face for ./hbp enrol come as uploads: each checked as what it says it is (a WAV of 5-60 s,
    a JPEG's or a PNG's header and size), size-limited, kept 0600 in a 0700 folder under an id; the action names
    the id alone, and its command gets the manager's own path; an expired or unknown id is refused."""
    now = [time.time()]
    uploads = A.Uploads(tmp_path / "uploads", clock=lambda: now[0])
    voice = uploads.add("voice", "audio/wav", _wav(12.0))
    assert voice["seconds"] == 12.0 and voice["rate"] == 16000 and A.UPLOAD_ID.match(voice["id"])
    face = uploads.add("face", "image/png", _png(128, 160))
    assert (face["width"], face["height"], face["format"]) == (128, 160, "png")
    photo = uploads.add("face", "image/jpeg", _jpeg(640, 480))
    assert (photo["width"], photo["height"], photo["format"]) == (640, 480, "jpeg")
    assert stat.S_IMODE((tmp_path / "uploads").stat().st_mode) == 0o700
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in (tmp_path / "uploads").iterdir())
    for kind, kinds, data, why in [("voice", "audio/wav", _wav(2.0), "5"), ("voice", "audio/wav", _wav(90.0), "60"),
                                   ("voice", "image/png", _wav(12.0), "send"), ("voice", "audio/wav", _png(64, 64), "WAV"),
                                   ("face", "image/png", _png(8, 8), "pixels"), ("face", "image/jpeg", b"\xff\xd8\xff",
                                                                                 "frame"),
                                   ("face", "image/png", b"<svg/>" * 10, "JPEG or a PNG"), ("face", "image/gif", b"GIF89a", "send"),
                                   ("mind", "text/plain", b"x", "only"), ("face", "image/png", b"", "at most")]:
        with pytest.raises(A.Refused, match=why):
            uploads.add(kind, kinds, data)
    waiting = A.Proposals(uploads=uploads)
    proposal = waiting.add("enrol", {"voice": voice["id"], "face": face["id"]})
    assert proposal.args == {"voice": voice["id"], "face": face["id"], "name": None, "role": None}
    assert proposal.words == ["enrol", "--voice", str(tmp_path / "uploads" / f"{voice['id']}.wav"), "--face",
                              str(tmp_path / "uploads" / f"{face['id']}.png"), "--role", "owner"]
    assert proposal.typed == "enrol"
    with pytest.raises(A.Refused, match="no such upload"):
        waiting.add("enrol", {"voice": face["id"]})                          # a photo is not a voice
    with pytest.raises(A.Refused, match="no such upload"):
        waiting.add("enrol", {"voice": "f" * 32})
    with pytest.raises(A.Refused, match="takes no files"):
        A.command("enrol", {"voice": voice["id"]})
    now[0] += A.UPLOAD_SECONDS + 1
    with pytest.raises(A.Refused, match="expired"):
        waiting.add("enrol", {"voice": voice["id"]})
    uploads.sweep()
    assert not list((tmp_path / "uploads").iterdir())


def test_the_manager_takes_an_upload_and_forgets_it_once_its_action_ran(served):
    """POST /api/upload?kind=voice|face, with the console token: the file's own type, its size limited; the
    enrolment that names it runs ./hbp enrol with its path, and the file is gone after."""
    port, manager, backend, tmp_path = served

    def send(kind, data, content):
        return _ask(port, "POST", f"/api/upload?kind={kind}", raw=data, headers={"Content-Type": content})

    code, said, _ = _ask(port, "POST", "/api/upload?kind=voice", raw=_wav(12.0), token="",
                         headers={"Content-Type": "audio/wav"})
    assert code == 401
    code, voice, _ = send("voice", _wav(12.0), "audio/wav")
    assert code == 200 and voice["seconds"] == 12.0
    code, said, _ = send("voice", _png(64, 64), "audio/wav")
    assert code == 400 and "WAV" in said["error"]
    code, said, _ = _ask(port, "POST", "/api/upload?kind=voice", raw=b"\0" * 64,       # it says more than may come
                         headers={"Content-Type": "audio/wav", "Content-Length": str(M.MAX_UPLOAD + 1)})
    assert code == 413
    code, proposal, _ = _ask(port, "POST", "/api/propose", {"action": "enrol", "args": {"voice": voice["id"]}})
    assert code == 200 and proposal["command"].startswith("./hbp enrol --voice ") and voice["id"] in proposal["command"]
    code, job, _ = _ask(port, "POST", "/api/confirm", {"id": proposal["id"], "typed": "enrol"})
    for _ in range(200):
        if manager.job.ended and len(backend.recorded) >= 2:
            break
        time.sleep(0.02)
    assert backend.ran[-1][:2] == ["enrol", "--voice"]
    assert not (tmp_path / "console" / "uploads" / f"{voice['id']}.wav").exists()
    steps = [line["step"] for line in manager.log.last()]
    assert "uploaded" in steps and "refused" in steps


def test_the_world_and_the_anchors_are_set_only_on_the_machine_that_holds_them(tmp_path):
    """The world's library and person-runner are this machine's setting only where the world runs here (else
    ./hbp setup world would give it the role), and so is starting its house fresh; the anchors are the main
    machine's."""
    backend = Fake()
    manager = M.Manager(backend, TOKEN, A.Log(tmp_path))
    assert manager.propose({"action": "world_settings", "args": {"people": "on"}})["action"] == "world_settings"
    backend.data["status"]["this"]["roles"] = ["spark"]
    backend.forget()
    with pytest.raises(A.Refused, match="world PC"):
        manager.propose({"action": "world_settings", "args": {"people": "on"}})
    with pytest.raises(A.Refused, match="world PC"):
        manager.propose({"action": "world_fresh", "args": {}})
    assert manager.propose({"action": "anchors", "args": {"host": "nas.lan"}})["typed"] == ""
    backend.data["status"]["this"]["roles"] = ["world"]
    with pytest.raises(A.Refused, match="main machine"):
        manager.propose({"action": "anchors", "args": {"host": "nas.lan"}})


def test_every_action_has_a_control_on_the_page():
    """Nothing the console may do is reachable only through its API: every allow-listed action is asked for by
    a control of the page (its Nights' teacher by night among them, which handover.py tells the owner to use)."""
    script = (STATIC / "console.js").read_text()
    asked = {name for pair in re.findall(r'act\((?:\w+ \? "(\w+)" : )?"(\w+)"', script) for name in pair if name}
    assert set(A.ACTIONS) <= asked, sorted(set(A.ACTIONS) - asked)
    assert "/api/upload?kind=" in script                          # the files an enrolment takes
