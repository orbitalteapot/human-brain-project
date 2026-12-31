"""Every part the console shows can be moved from it, and the first deployment runs all of them.

The audit's findings, each shown here: the household's small models are a service of the deployment,
run where the placement plan puts them, their model made by ./hbp fetch from the maker's own files and
checked, each person's "mind" written by ./hbp (the owner's own kept), the person-runner on where the
world runs beside the life (I2); its computer's web gateway runs where the plan puts it, its key made anew
for each machine and carried with the code writer's settings by the agent's fixed step, the old machine's
removed (I1); a part that still cannot move from the page is not draggable and says why (I1); self-change
has a writer on the first deployment (its home advisor, through the same checks and gate), the code
writer's settings are an ./hbp command and a console action (its key a terminal step), and ./hbp check is
red where a gateway runs with no writer at all (I3); the life's typed lines are on its page API and in
./hbp status --json, its tick on its machine's card (I10).
"""

from __future__ import annotations

import json
import stat
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_hbp import REPO, _cfg, _load, _run, hbp  # noqa: F401

from brain import machines
from brain import placement as P
from brain.console import actions as A
from brain.console import agent as AG
from brain.console import views



def _people_model():
    """scripts/people_model.py, the household's model's maker."""
    return _load("people_model_for_tests", REPO / "scripts" / "people_model.py")


def _home(tmp_path: Path) -> Path:
    """An owner's settings folder (0700)."""
    home = tmp_path / "hbp"
    home.mkdir(mode=0o700, exist_ok=True)
    return home


def _one_machine(tmp_path, monkeypatch, people=None, extra=None):
    """One machine for everything (``this``), its plan holding the brain in RAM and the household's models at
    ``people`` (an entry), with the advisor beside the life."""
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")
    home = _home(tmp_path)
    cfg = _cfg("all", spark={"address": "192.168.1.10"})
    plan = {"brain": {"machine": "this", "mode": "cpu", "card": "cpu"},
            "roles": {"advisor": {"machine": "this", "card": "cpu"}, **({"people": people} if people else {}),
                      **(extra or {})}}
    hbp.save_placement(home, plan)
    cfg["placement"] = hbp.load_placement(home)
    cfg["_home"] = str(home)
    return cfg, home


# ------------------------------------------------------------------ I2: the household's models
def test_the_household_models_are_a_service_run_on_the_card_or_cpu_the_plan_gives_them(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    import test_wiring

    assert P.SERVICES["people"] == ("people-models",) and P.PLACED["people"] == "people-models"
    cfg, home = _one_machine(tmp_path, monkeypatch, people={"machine": "this", "card": "cpu"})
    assert {"people-models", "people"} <= set(hbp.role_profiles(cfg))       # the service, and the person-runner
    assert "compose.people-models.yaml" in [f.name for f in hbp.compose_files(cfg)]
    deployed = test_wiring.render(cfg, home)
    service = deployed["services"]["people-models"]
    assert service["image"] == machines.ADVISOR_RUNTIME["images"]["server"] and "@sha256:" in service["image"]
    assert service["read_only"] and service["cap_drop"] == ["ALL"] and service["user"] == "10016:10016"
    assert service["volumes"] == {"/srv/hbp/models": {"source": "models", "read_only": True}}
    command = service["command"]
    people_model = _people_model()
    assert command[0] == f"{people_model.FOLDER}/{people_model.file_name()}" == \
        "/srv/hbp/models/people/Qwen3-1.7B-Q4_K_M.gguf"
    assert command[command.index("--alias") + 1] == "qwen3-1.7b" and command[command.index("--parallel") + 1] == "4"
    assert command[command.index("--ctx-size") + 1] == "16384" and "--no-webui" in command
    assert service["networks"]["world"]["aliases"] == ["people-models"]
    assert service["ports"] == ["127.0.0.1:8081:8081"]                       # the world is beside it
    assert deployed["services"]["world"]["environment"]["HBP_MINDS"]         # its minds' digest: a change restarts it
    # On a card: llama.cpp's CUDA image, the model's every layer there.
    cfg["placement"]["roles"]["people"] = {"machine": "this", "card": "1"}
    entry = hbp.cards_overlay(cfg)["services"]["people-models"]
    assert entry["image"] == machines.ADVISOR_RUNTIME["images"]["server-cuda"]
    assert entry["environment"] == {"LLAMA_ARG_N_GPU_LAYERS": "999"}
    assert entry["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["1"]
    # Placed nowhere (on the owner's phones): no service here.
    cfg["placement"]["roles"]["people"] = None
    assert "people-models" not in hbp.role_profiles(cfg) and hbp.people_url(cfg) == ""


def test_the_world_names_the_household_models_for_each_person_and_keeps_the_owners_own(tmp_path, monkeypatch):
    cfg, home = _one_machine(tmp_path, monkeypatch, people={"machine": "this", "card": "cpu"})
    written = hbp.household_minds(cfg, home)
    data = json.loads(written.read_text())
    assert stat.S_IMODE(written.stat().st_mode) == 0o600 and data["written_by"] == hbp.PEOPLE_MIND_BY
    assert {card["name"]: card["mind"]["url"] for card in data["household"]} == \
        {name: "http://people-models:8081/v1" for name in ("Marit", "Tobias", "Ingrid", "Nora")}
    source = json.loads((REPO / "world" / "household.json").read_text())
    assert data["nature"] == source["nature"] and data["host"] == source["host"]     # the repository's household
    assert hbp.household_minds(cfg, home) is None                                     # written once, not again
    # The models on another machine: its agent's address on the home network.
    (home / "agents").mkdir()
    (home / "agents" / "laptop.json").write_text(json.dumps({"address": "192.168.1.31"}))
    cfg["placement"]["roles"]["people"] = {"machine": "laptop", "card": "0"}
    assert hbp.people_url(cfg) == "http://192.168.1.31:8081/v1" and not hbp.people_models_here(cfg)
    # The owner's own file, one person on a phone: only ./hbp's minds change; the phone's and the rest are kept.
    own = json.loads(json.dumps(source))
    own["household"][0]["mind"] = {"url": "http://192.168.1.77:8080/v1", "model": "phone"}
    own["minds"]["timeout"] = 30
    (home / "household.json").write_text(json.dumps(own))
    hbp.household_minds(cfg, home)
    data = json.loads((home / "household.json").read_text())
    assert "written_by" not in data and data["minds"]["timeout"] == 30
    assert data["household"][0]["mind"] == {"url": "http://192.168.1.77:8080/v1", "model": "phone"}
    assert all(card["mind"]["url"] == "http://192.168.1.31:8081/v1" for card in data["household"][1:])
    # Placed nowhere: ./hbp's minds go (templates), the phone's stays.
    cfg["placement"]["roles"]["people"] = None
    hbp.household_minds(cfg, home)
    data = json.loads((home / "household.json").read_text())
    assert data["household"][0]["mind"]["model"] == "phone" and all(not c["mind"] for c in data["household"][1:])
    # The person-runner: on where the world runs beside the life; as the owner said, else.
    assert hbp.defaults()["world"]["people"] == "" and hbp.people_runner_on(cfg)
    assert not hbp.people_runner_on(_cfg("world")) and hbp.people_runner_on(_cfg("world", world={"people": True}))
    assert not hbp.people_runner_on(_cfg("all", world={"people": False}))


def test_fetch_makes_the_household_model_from_its_makers_files_with_llama_cpps_tools(tmp_path, monkeypatch):
    cfg, home = _one_machine(tmp_path, monkeypatch, people={"machine": "this", "card": "cpu"})
    hbp.save(cfg, home)
    code, ran = _run(tmp_path, monkeypatch, "fetch")
    assert code == 0
    lines = [" ".join(command) for command in ran]
    full = machines.ADVISOR_RUNTIME["images"]["full"]

    def first(*words):
        return next(i for i, line in enumerate(lines) if all(w in line for w in words))

    order = [first("people_model.py", "download"), first(full, "--convert", "people"), first(full, "--quantize", "people"),
             first("people_model.py", "inspect"), first(full, "--run-legacy", "people", "The capital of Norway is"),
             first("people_model.py", "record"), first("people_model.py", "clean")]
    assert order == sorted(order)
    for line in lines:
        if full in line and "people" in line:
            assert "--network none" in line and "@sha256:" in line              # no network for its tools
    assert any(line.startswith("docker compose") and " pull " in f" {line} " and "people-models" in line for line in lines)
    # Placed on a machine from the console: its agent's fetch --missing makes it there too.
    code, ran = _run(tmp_path, monkeypatch, "fetch", "--missing")
    assert code == 0 and any("people_model.py download" in " ".join(c) for c in ran)
    # ./hbp add no longer tells the owner to start it by hand.
    words = hbp.people_words({"gpus": []})
    assert "docker run" not in words and "place people" in words and "never run" not in words


def _gguf(path: Path, architecture: str, file_type: int = 15) -> None:
    """A GGUF header (the spec's layout) with an architecture and a file type."""
    def string(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    pairs = [string("general.architecture") + struct.pack("<I", 8) + string(architecture),
             string("general.file_type") + struct.pack("<II", 4, file_type)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + b"".join(pairs) + b"\0" * 64)


def test_the_household_model_is_checked_file_by_file_and_kept_only_once_verified(tmp_path):
    people_model = _people_model()
    assert people_model.MODEL == machines.HOUSEHOLD["model"] == "Qwen/Qwen3-1.7B"
    assert len(people_model.REVISION) == 40 and all(len(f["sha256"]) == 64 for f in people_model.FILES.values())
    assert {"model-00001-of-00002.safetensors", "config.json", "tokenizer.json"} <= set(people_model.FILES)
    source = tmp_path / "source"
    source.mkdir()
    for name, want in people_model.FILES.items():               # every file there, but not the maker's bytes
        if want["bytes"] < 1 << 20:
            (source / name).write_bytes(b"x" * int(want["bytes"]))
    problems = people_model.source_problems(str(source))
    assert any("model-00001-of-00002.safetensors is missing" in p for p in problems)
    assert "config.json's SHA-256 is not the one pinned" in problems
    where = people_model.paths(str(tmp_path / "people"), str(tmp_path))
    _gguf(Path(where["part"]), "qwen35")                          # not this model: refused, nothing in place
    assert people_model.record(where, "The capital of Norway is Oslo.") == 1 and not Path(where["gguf"]).exists()
    _gguf(Path(where["part"]), "qwen3")
    assert people_model.record(where, "The capital of Norway is Bergen.") == 1      # the sample did not answer
    assert people_model.record(where, "The capital of Norway is Oslo.") == 0
    manifest = json.loads(Path(where["manifest"]).read_text())
    assert manifest["revision"] == people_model.REVISION and len(manifest["sha256"]) == 64
    assert manifest["source_files"] == {name: f["sha256"] for name, f in people_model.FILES.items()}
    assert people_model.status(where)["verified"]
    Path(where["gguf"]).write_bytes(b"GGUF")
    assert not people_model.status(where)["verified"]


# ------------------------------------------------------------------ I1: the gateway goes where the plan puts it
def test_the_gateway_runs_where_the_plan_puts_it_with_a_key_made_for_that_machine(tmp_path, monkeypatch):
    cfg, home = _one_machine(tmp_path, monkeypatch, extra={"gateway": {"machine": "gpupc"}})
    (home / "agents").mkdir()
    (home / "agents" / "gpupc.json").write_text(json.dumps({"address": "192.168.1.40"}))
    cfg["gateway"]["code_writer"].update(enabled=True, model="test-model", requests=4)
    hbp.write_private(home / hbp.CODE_WRITER_KEY, "sk-test-" + "k" * 40 + "\n")
    assert not hbp.gateway_here(cfg) and hbp.gateway_mode(cfg) == "relay"          # "all" no longer runs it here
    assert hbp.gateway_target(cfg) == "192.168.1.40:47480"
    assert "gateway" not in hbp.role_profiles(cfg) and "web-relay" in hbp.role_profiles(cfg)
    hbp.render(cfg, home)
    made = json.loads((home / hbp.GATEWAY_KEY).read_text())
    assert made["machine"] == "gpupc" and stat.S_IMODE((home / hbp.GATEWAY_KEY).stat().st_mode) == 0o600
    handoff = hbp.gateway_handoff(cfg, home, "gpupc")
    assert handoff["identity"] == made["identity"] and handoff["key"] == made["key"] and "192.168.1.10" in handoff["from"]
    assert handoff["writer"]["model"] == "test-model" and handoff["writer"]["requests"] == 4
    assert handoff["writer_key"] == "sk-test-" + "k" * 40 and not AG.gateway_problem(handoff)
    assert hbp.gateway_handoff(cfg, home, "laptop") == {}                          # only the machine it is given
    # Another machine: a new key, so the old one's stops working.
    cfg["placement"]["roles"]["gateway"] = {"machine": "laptop"}
    again = hbp.gateway_handoff(cfg, home, "laptop")
    assert again["identity"] != handoff["identity"] and again["key"] != handoff["key"]
    # Back here: the gateway beside the life again, no key needed.
    cfg["placement"]["roles"]["gateway"] = {"machine": "this"}
    assert hbp.gateway_mode(cfg) == "local" and "gateway" in hbp.role_profiles(cfg)
    # On the machine it was given (its agent's name), set up for nothing of the gateway: it runs there.
    agent_home = tmp_path / "gpupc"
    (agent_home / "agent").mkdir(parents=True)
    (agent_home / "agent" / "agent.json").write_text(json.dumps({"name": "gpupc"}))
    there = _cfg("gpu")
    there["_home"] = str(agent_home)
    there["placement"] = {"roles": {"gateway": {"machine": "gpupc"}}}
    assert hbp.gateway_mode(there) == "remote" and "gateway" in hbp.role_profiles(there)
    assert hbp.gateway_here(there)
    # A machine set up as the gateway PC that the plan no longer names stops it.
    old = _cfg("gpu", "gateway")
    old["_home"] = str(agent_home)
    old["placement"] = {"roles": {"gateway": {"machine": "laptop"}}}
    assert hbp.gateway_mode(old) == "" and "gateway" not in hbp.role_profiles(old)


class Here(AG.Here):
    """This machine, but ./hbp up and ./hbp fetch --missing only counted."""

    def __init__(self, home: Path, roles):
        super().__init__(home, Path("/nonexistent/hbp"))
        self._roles, self.order = list(roles), []
        home.mkdir(parents=True, exist_ok=True)
        (home / "hbp.json").write_text(json.dumps({"roles": self._roles, "gpu": {"hosts": "features"}}))

    def roles(self):
        return list(self._roles)

    def up(self):
        self.order.append("up")
        return 0, ["up"]

    def fetch(self):
        self.order.append("fetch")
        return 0, ["fetch"]


LAPTOP = {"name": "laptop", "kind": "gpu", "counted": True, "memory": 16 * 2 ** 30,
          "cards": [{"name": "GeForce RTX 2060", "memory": 6 * 2 ** 30, "capability": "7.5"}]}


def test_the_agent_takes_the_gateway_by_its_fixed_step_and_gives_it_up_when_it_goes(tmp_path):
    here = Here(tmp_path / "laptop", ["gpu"])
    key = "ab" * 32
    handoff = {"identity": "hbp-spark-1234", "key": key, "from": ["192.168.1.10"],
               "writer": {"enabled": True, "model": "test-model", "requests": 4}, "writer_key": "sk-test-" + "k" * 40}
    plan = {"roles": {"gateway": {"machine": "laptop"}}}
    assignment = P.assignment(plan, "laptop")
    out = AG.apply(assignment, plan, LAPTOP, here, gateway=handoff)
    assert out["ok"] and here.order == ["up"] and any("paired with the main machine" in c for c in out["changed"])
    held = json.loads((here.home / "gateway.key").read_text())
    assert held == {"identity": "hbp-spark-1234", "key": key} and here.gateway_identity() == "hbp-spark-1234"
    for name in ("gateway.key", "code-writer.key", "hbp.json"):
        assert stat.S_IMODE((here.home / name).stat().st_mode) == 0o600
    settings = json.loads((here.home / "hbp.json").read_text())["gateway"]
    assert settings["from"] == ["192.168.1.10"] and settings["code_writer"]["model"] == "test-model"
    log = (here.home / "agent" / "applied.jsonl").read_text()
    assert key not in log and "sk-test" not in log                              # never a key in its log
    # Anything but the fixed fields, or a field that does not read: the whole assignment refused.
    for bad in ({**handoff, "command": "rm -rf /"}, {**handoff, "key": "ab"}, {**handoff, "from": ["evil.example"]},
                {**handoff, "writer": {"model": 7}}, {**handoff, "writer": {"shell": "x"}},
                {**handoff, "writer_key": "two\nlines of a key, 1234567890"}):
        refused = Here(tmp_path / f"r{len(str(bad))}", ["gpu"])
        out = AG.apply(assignment, plan, LAPTOP, refused, gateway=bad)
        assert not out["ok"] and "does not read" in out["problems"][0] and refused.order == []
        assert not (refused.home / "gateway.key").exists()
    # Given without its pairing: it waits for one, said.
    waiting = Here(tmp_path / "waiting", ["gpu"])
    assert any("no key from the main machine" in w for w in AG.apply(assignment, plan, LAPTOP, waiting)["waiting"])
    # The plan gives the gateway to another machine: its key and the API key's copy go, ./hbp up stops it here.
    moved = {"roles": {"gateway": {"machine": "gpupc"}}}
    out = AG.apply(P.assignment(moved, "laptop"), moved, LAPTOP, here)
    assert out["ok"] and not (here.home / "gateway.key").exists() and not (here.home / "code-writer.key").exists()
    assert any("stopped here" in c for c in out["changed"])
    # The household's models placed here: their model fetched (where missing) before ./hbp up.
    people = {"roles": {"people": {"machine": "laptop", "card": "0"}}}
    fresh = Here(tmp_path / "people", ["world"])
    assert AG.apply(P.assignment(people, "laptop"), people, LAPTOP, fresh)["ok"] and fresh.order == ["fetch", "up"]


def test_the_main_machine_sends_the_pairing_and_the_visitors_file_with_the_part(tmp_path):
    home = _home(tmp_path)
    P.save(home, {"roles": {"gateway": {"machine": "pc"}, "world": {"machine": "pc", "card": "0"}}})
    pairing = {"identity": "hbp-spark-1", "key": "cd" * 32, "from": ["192.168.1.10"], "writer": {"model": "test-model"}}
    door = AG.Door(home, record=lambda step, data: "", log=lambda text: None, gateway=lambda name: dict(pairing),
                   visitors=lambda: '{"visitors": []}')
    door.hellos["pc"] = {"gateway": "", "visitors": ""}
    body = door.assignment_for("pc")
    assert body["gateway"] == pairing and body["visitors"] == '{"visitors": []}'
    import hashlib

    door.hellos["pc"]["visitors"] = hashlib.sha256(b'{"visitors": []}').hexdigest()     # it holds this one
    assert "visitors" not in door.assignment_for("pc")
    sent = door.sent_as(body)
    assert "cd" * 32 not in sent                                                 # what decides a resend: never the key
    pairing["writer"] = {"model": "test-model", "requests": 9}
    assert door.sent_as(door.assignment_for("pc")) != sent                      # new writer settings: sent again
    P.save(home, {"roles": {"senses": {"machine": "pc", "card": "0"}}})
    assert "gateway" not in door.assignment_for("pc") and "visitors" not in door.assignment_for("pc")


def test_a_part_that_cannot_move_now_is_not_draggable_and_says_why():
    from brain.console.demo import owner_set

    data = owner_set(time.time())
    status = dict(data["status"], life={"tick": data["tick"]})
    view = views.machines_view(status)
    assert all(block["fixed"] == "" for block in view["blocks"])                # every part moves from the page
    away = views.machines_view(dict(status, trip={"where": "away", "host": "me@rented"}))
    fixed = {b["role"]: b["fixed"] for b in away["blocks"] if b["fixed"]}
    assert set(fixed) == {"brain", "world"} and "away on a training trip" in fixed["brain"]
    night = json.loads(json.dumps(status))
    night["plan"]["roles"]["teacher"] = {"machine": "xeon", "card": "1", "night_only": True}
    teacher = next(b for b in views.machines_view(night)["blocks"] if b["role"] == "teacher")
    assert "Nights" in teacher["fixed"]
    script = (REPO / "brain" / "console" / "static" / "console.js").read_text()
    button = script[script.index("function blockButton"):script.index("function tickLine")]
    assert button.index("if (block.fixed)") < button.index("return node;") < button.index("dragSource(node, block)")


# ------------------------------------------------------------------ I3: who writes its code changes
def test_on_the_first_deployment_its_home_advisor_writes_its_code_changes(tmp_path, monkeypatch):
    from test_review_deploy import _set_up_the_pc

    cfg = _set_up_the_pc(tmp_path, monkeypatch)
    home = tmp_path / "hbp"
    assert hbp.advisor_here(cfg) and not hbp.code_writer_on(cfg) and hbp.home_writer_on(cfg)
    assert "--home-writer advisor:http://advisor:8090" in hbp.life_env(cfg)["LIFE_ARGS"]
    status = hbp.writer_status(cfg, home)
    assert status["writes"] == "advisor" and "home advisor" in status["words"]
    report = hbp.Report()
    hbp.check_writer(cfg, report)
    assert [row[1] for row in report.rows] == ["note"]
    # The household's models and the person-runner run on the first deployment too.
    assert {"people-models", "people"} <= set(hbp.role_profiles(cfg)) and hbp.people_url(cfg)
    # No advisor beside it, and no code writer: red, and self-change is off, said.
    cfg["spark"]["home_writer"] = False
    report = hbp.Report()
    hbp.check_writer(cfg, report)
    assert report.rows[0][:2] == ("code writer", "FAIL") and "self-change is off" in report.rows[0][2]
    assert hbp.writer_status(cfg, home)["writes"] == "" and "--home-writer" not in hbp.life_env(cfg)["LIFE_ARGS"]
    # The code writer on, with a model: no row of its own here (its own checks say the rest).
    cfg["gateway"]["code_writer"].update(enabled=True, model="test-model")
    report = hbp.Report()
    hbp.check_writer(cfg, report)
    assert report.rows == []


def test_the_code_writer_is_set_by_one_command_its_key_at_the_terminal_only(tmp_path, monkeypatch):
    cfg, home = _one_machine(tmp_path, monkeypatch)
    hbp.save(cfg, home)
    with pytest.raises(SystemExit, match="needs a model"):
        _run(tmp_path, monkeypatch, "code-writer", "--on")
    key = tmp_path / "anthropic.key"
    key.write_text("sk-test-" + "k" * 40 + "\n")
    key.chmod(0o644)
    with pytest.raises(SystemExit, match="can be read by others"):
        _run(tmp_path, monkeypatch, "code-writer", "--on", "--model", "test-model", "--key-file", str(key))
    key.chmod(0o600)
    code, ran = _run(tmp_path, monkeypatch, "code-writer", "--on", "--model", "test-model", "--key-file", str(key),
                     "--requests", "3")
    assert code == 0
    saved = json.loads((home / "hbp.json").read_text())["gateway"]["code_writer"]
    assert saved["enabled"] and saved["model"] == "test-model" and saved["requests"] == 3
    assert stat.S_IMODE((home / hbp.CODE_WRITER_KEY).stat().st_mode) == 0o600
    assert any(c[-3:-1] == ["up", "-d"] or ("up" in c and "-d" in c) for c in ran)       # applied: ./hbp up here
    life = (home / "life.env").read_text()
    assert "--code-writer /run/hbp-code/code.sock" in life and "--home-writer" in life   # its home advisor behind it
    code, _ = _run(tmp_path, monkeypatch, "code-writer", "--off", "--no-home", "--no-apply")
    assert code == 0 and not json.loads((home / "hbp.json").read_text())["gateway"]["code_writer"]["enabled"]
    assert (home / hbp.CODE_WRITER_KEY).exists()                                # off keeps the key
    assert "--home-writer" not in (home / "life.env").read_text()


def _answer(content: dict) -> dict:
    """llama.cpp's server's chat answer holding ``content`` as its JSON."""
    return {"choices": [{"message": {"content": json.dumps(content)}}]}


def test_the_home_advisor_writes_small_changes_through_the_code_writers_own_checks(tmp_path):
    from world.code_writer import CHOOSE_SCHEMA
    from world.home_writer import REQUESTS, EitherWriter, HomeWriter

    repo = tmp_path / "repo"
    (repo / "brain").mkdir(parents=True)
    (repo / "brain" / "small.py").write_text("x = 1\n")
    (repo / "brain" / "large.py").write_text("y = 2\n" * 3000)
    asked = []
    answers = []

    def call(body, seconds):
        asked.append(body)
        if body["path"] == "/health":
            return {}
        return answers.pop(0)

    writer = HomeWriter("http://127.0.0.1:8090", repo=repo, call=call, yield_file=str(tmp_path / "no-yield"))
    assert writer.present() and writer.status()["reachable"]
    catalogue = [{"path": "brain/small.py", "summary": "a small module"}, {"path": "brain/large.py", "summary": "big"}]
    answers.append(_answer({"files": ["brain/small.py"], "why": "it holds the weakness"}))
    chosen = writer.choose("naming who spoke", "", catalogue, 600.0)
    assert chosen["files"] == ["brain/small.py"] and chosen["writer"] == "the home advisor"
    request = asked[-1]
    assert request["response_format"]["json_schema"]["schema"] == CHOOSE_SCHEMA
    assert "brain/small.py" in request["messages"][1]["content"] and "brain/large.py" not in request["messages"][1]["content"]
    answers.append(_answer({"summary": "s", "files": [{"path": "brain/guard/gatekeeper.py", "content": "x\n"}],
                            "why_it_should_help": "w"}))
    refused = writer.write("naming who spoke", "", [{"path": "brain/small.py", "content": "x = 1\n"}], 600.0)
    assert refused["refused"] and "protected" in refused["reason"]                  # the code writer's own check
    big = writer.write("w", "", [{"path": "brain/large.py", "content": "y = 2\n" * 3000}], 600.0)
    assert big["refused"] and big["code"] == "size"
    answers.append(_answer({"summary": "s", "files": [{"path": "brain/small.py", "content": "x = 2\n"}],
                            "why_it_should_help": "w"}))
    written = writer.write("w", "", [{"path": "brain/small.py", "content": "x = 1\n"}], 600.0)
    assert written["files"] == [{"path": "brain/small.py", "content": "x = 2\n"}]
    while not writer.unavailable():                                              # its requests a night
        answers.append(_answer({"files": ["brain/small.py"], "why": "w"}))
        writer.choose("w", "", catalogue, 600.0)
    assert "tonight" in writer.unavailable() and REQUESTS - writer.status()["tonight"] < 2
    (tmp_path / "no-yield").write_text("")                                       # a night it yields its memory
    assert "yields its memory" in writer.unavailable()
    with pytest.raises(ValueError):
        HomeWriter("http://8.8.8.8:8090", call=call)                             # off the home network

    class Owner:
        def __init__(self, there):
            self.there, self.asked = there, 0

        def present(self):
            return self.there

        def unavailable(self):
            return "" if self.there else "the code writer is unavailable"

        def choose(self, *args):
            self.asked += 1
            return {"files": ["brain/small.py"], "why": "w"}

    owner = Owner(True)
    fresh = HomeWriter("http://127.0.0.1:8090", repo=repo, call=call, yield_file=str(tmp_path / "none"))
    either = EitherWriter(owner, fresh)
    assert either.choose("w", "", catalogue, 600.0)["files"] and owner.asked == 1   # the owner's first
    owner.there = False
    answers.append(_answer({"files": ["brain/small.py"], "why": "w"}))
    assert either.choose("w", "", catalogue, 600.0)["writer"] == "the home advisor" and owner.asked == 1


def test_the_life_is_given_its_writers_as_the_settings_say():
    import live_in_world
    from world.code_relay import CodeWriterClient
    from world.home_writer import EitherWriter, HomeWriter

    both = live_in_world.code_writer_of(SimpleNamespace(code_writer="/run/hbp-code/code.sock",
                                                        home_writer="advisor:http://127.0.0.1:8090"))
    assert isinstance(both, EitherWriter) and isinstance(both.first, CodeWriterClient)
    assert isinstance(both.second, HomeWriter)
    assert isinstance(live_in_world.code_writer_of(SimpleNamespace(code_writer=None,
                                                                   home_writer="advisor:http://127.0.0.1:8090")),
                      HomeWriter)
    assert live_in_world.code_writer_of(SimpleNamespace(code_writer=None, home_writer="")) is None
    assert "--home-writer" in live_in_world.build_parser().format_help()


# ------------------------------------------------------------------ I10: the life's typed lines, in containers
class Living:
    """A life's stand-in: its tick's timing, how it is, its name, the embodied measures."""

    def __init__(self):
        self.timing = {"ticks": 100, "seconds": 300.0, "world_seconds": 20.0, "brain_seconds": 280.0}
        self.args = SimpleNamespace(lockstep=True)
        self.identity = SimpleNamespace(describe=lambda: "Its name is Mira.")
        self.measured = 0

    def latency(self):
        import live_in_world

        return live_in_world.Living.latency(self)

    def tick_shares(self):
        import live_in_world

        return live_in_world.Living.tick_shares(self)

    def how(self):
        return "Rested."

    def embodied(self, say=print):
        self.measured += 1
        say("mirror mark: 0.7")
        return ["mirror mark: 0.7"]


def test_the_lifes_typed_lines_are_on_its_page_behind_its_token():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import live_in_world
    from brain.interface.server import create_app

    token = "p" * 48
    app = create_app(session=None, mode="training", page_token=token)
    life = Living()
    live_in_world.life_routes(app, life)
    client = TestClient(app, base_url="http://127.0.0.1:8080")
    owner = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/life/latency").status_code == 401                    # the page token, as every route
    tick = client.get("/api/life/latency", headers=owner).json()
    assert tick["tick_ms"] == 3000.0 and tick["brain_ms"] == 2800.0 and tick["world_ms"] == 200.0
    assert tick["brain_share"] == 0.933 and tick["world_share"] == 0.067 and tick["budget_ms"] == 200.0
    assert client.get("/api/life/how", headers=owner).json() == {"text": "Rested."}
    assert client.get("/api/life/name", headers=owner).json() == {"text": "Its name is Mira."}
    begun = client.post("/api/life/embodied", headers=owner, json={}).json()
    assert begun["begun"] is True
    for _ in range(100):
        said = client.get("/api/life/embodied", headers=owner).json()
        if not said["running"]:
            break
        time.sleep(0.02)
    assert said["lines"] == ["mirror mark: 0.7"] and life.measured == 1
    now = client.get("/api/life/now", headers=owner).json()
    assert now["name"] == "Its name is Mira." and now["latency"]["ticks"] == 100 and now["embodied"]["lines"]


def test_status_json_says_the_tick_and_the_console_shows_it_on_its_machine(tmp_path, monkeypatch):
    seen = {}

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            seen["auth"], seen["path"] = self.headers.get("Authorization"), self.path
            body = json.dumps({"latency": {"ticks": 9, "tick_ms": 300.0, "brain_ms": 250.0, "world_ms": 50.0,
                                           "brain_share": 0.833, "world_share": 0.167, "budget_ms": 200.0},
                               "how": "Rested.", "name": "Mira", "embodied": {"running": False}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    import ssl

    cfg, home = _one_machine(tmp_path, monkeypatch)
    hbp.ensure_door_tls(cfg, home)                       # the door answers over TLS alone, with its own certificate
    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(home / hbp.DOOR_TLS / "cert.pem"), str(home / hbp.DOOR_TLS / "key.pem"))
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        cfg["ports"] = {"life": server.server_address[1]}          # the life's page's port is a setting
        hbp.write_private(home / "page-token", "t" * 48 + "\n")
        said = hbp.life_now(cfg, home, hbp.Docker(dry=False))
    finally:
        server.shutdown()
        server.server_close()
    assert seen == {"auth": "Bearer " + "t" * 48, "path": "/api/life/now"}
    assert said["tick"]["brain_share"] == 0.833 and said["how"] == "Rested." and said["name"] == "Mira"
    from brain.console.demo import owner_set

    data = owner_set(time.time())
    view = views.machines_view(dict(data["status"], life=said))
    xeon = next(m for m in view["machines"] if m["name"] == "xeon")
    assert xeon["tick"]["brain_share"] == 0.833 and xeon["tick"]["real_time"] is False
    assert xeon["life"] == {"name": "Mira", "how": "Rested."}
    assert all("tick" not in m for m in view["machines"] if m["name"] != "xeon")
    guide = (REPO / "docs" / "first-deployment.md").read_text()
    assert "At its terminal" not in guide and "./hbp life latency" in guide
    assert A.command("life_embodied", {})[2] == ["life", "embodied"]
