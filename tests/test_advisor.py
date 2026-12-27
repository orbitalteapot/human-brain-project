"""The being's advisor: a large open model at home, consulted only when the being chooses to.

No model is downloaded here: the advisor's server is a stand-in on 127.0.0.1 written to the
shapes of llama.cpp's own server (its README at the pinned release: ``GET /health``, ``GET
/v1/models``, ``POST /v1/chat/completions``). What these pin (docs/advisor.md):

* the consult path end to end: the advisor named as a consultant (``advisor:URL``), the policy's
  consult sends the question and the turn goes on at once; the answer arrives later, as words the
  being perceives marked as the advisor's, kept as told, and credited to the advisor;
* the advisor cannot act or speak for the being: it is sent the question alone (no tools, no
  conversation, no memory, no state), is asked nothing the policy did not choose, and its answer is
  never the being's reply nor handed to a voice to word;
* the audit counts each consult (``InstrumentAudit``: ``submit``), and ``who_decides`` holds;
* each consultation is an ``advice`` row of the research record, its question and answer sealed;
* a slow, absent or busy advisor is unavailable: said, not offered, and the life goes on (a life's
  ticks run while it answers: the world never waits for it);
* fit places it on the PC's CPU beside the brain, counts its RAM, estimates its speed, and the
  whole machine fits; ./hbp renders it pinned and alone on its own network, makes its model with
  llama.cpp's own tools at fetch (the source kept until the model verifies), checks it, and times
  it with llama-bench.
"""

from __future__ import annotations

import json
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hbp import _cfg, _run, hbp  # noqa: E402
from test_interfaces_mind import make_session  # noqa: E402
from test_mind_round2 import Voice, favour, script, tiny  # noqa: E402,F401

from brain import machines  # noqa: E402
from brain.agency import advisor as advising  # noqa: E402
from brain.agency.build import build_mind, load_instrument  # noqa: E402
from brain.agency.mind import Instruments, Mind  # noqa: E402
from brain.agency.tools import ToolBox  # noqa: E402
from brain.eval.selfhood import HOLDS, VIOLATED, InstrumentAudit, who_decides  # noqa: E402
from brain.growth import fit, speed  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OWNER = "owner=cpu:128gb+1080+1070:12x2.7avx"
ANSWER = "Clouds float because their droplets are tiny and rising air holds them up."


# ------------------------------------------------------------------ the stand-in server
class StandIn(BaseHTTPRequestHandler):
    """llama.cpp's llama-server as its README says it answers: every request kept on the server."""

    def log_message(self, *args):
        pass

    def _json(self, code, value):
        raw = json.dumps(value).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        server = self.server
        server.seen.append(("GET", self.path, None))
        if self.path == "/health":
            self._json(503 if server.loading else 200, {"status": "loading model" if server.loading else "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "Qwen3.5-35B-A3B", "object": "model",
                                                         "meta": {"n_params": 34_660_610_688}}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        server = self.server
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        server.seen.append(("POST", self.path, body))
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        server.gate.wait(10)
        if server.delay:
            time.sleep(server.delay)
        self._json(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": server.answer},
                                      "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 61, "completion_tokens": 17, "total_tokens": 78}})


@pytest.fixture
def server():
    stand_in = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    stand_in.daemon_threads = True
    stand_in.seen, stand_in.answer, stand_in.delay, stand_in.loading = [], ANSWER, 0.0, False
    stand_in.gate = threading.Event()
    stand_in.gate.set()
    threading.Thread(target=stand_in.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield stand_in
    stand_in.gate.set()
    stand_in.shutdown()


def url(server) -> str:
    return f"http://127.0.0.1:{server.server_port}"


def asked(server):
    """The questions the stand-in was sent (chat requests' bodies)."""
    return [body for method, path, body in server.seen if path == "/v1/chat/completions"]


class Record:
    """The research capture as far as the advisor uses it: each row written."""

    def __init__(self):
        self.rows = []

    def write(self, kind, data=None, who="", tick=None):
        self.rows.append({"kind": kind, "data": dict(data or {}), "who": who, "tick": tick})


def advised_mind(tiny, tmp_path, server, voice=None):
    """The being with its advisor as its one consultant, assembled as every door assembles it."""
    def loader(spec, device):
        return voice if spec == "voice" else load_instrument(spec, device)

    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt", consult=[f"advisor:{url(server)}"],
                      voice="voice" if voice is not None else "", workspace=tmp_path / "workspace",
                      journal=tmp_path / "journal.txt", loader=loader)
    mind.explore = False
    advisor = mind.instruments.consultants["advisor"]
    advisor.research = Record()
    advisor.log = lambda text: None
    return mind, advisor


def heard_by(mind):
    """Every text the being perceives from now on, in order."""
    seen = []
    perceive = mind.session.perceive

    def recording(text, *args, **kwargs):
        seen.append(text)
        return perceive(text, *args, **kwargs)

    mind.session.perceive = recording
    return seen


# ------------------------------------------------------------------ the consult path
def test_a_consult_reaches_the_advisor_and_its_answer_comes_later_as_its_words(tiny, tmp_path, server):
    mind, advisor = advised_mind(tiny, tmp_path, server)
    assert list(mind.instruments.consultants) == ["advisor"] and advisor.advisor_name == "advisor"
    assert mind.advisors.innate["advisor"].score > 0.8                  # 35B, as its server says
    server.gate.clear()                                                 # it is still thinking
    perceived = heard_by(mind)
    script(mind, ["consult", "report"])
    started = time.monotonic()
    result = mind.turn("why do clouds float?", "Owner")
    assert time.monotonic() - started < 5.0 and advisor.busy           # the turn did not wait for it
    assert result["learned"] == [] and ANSWER not in result["reply"]
    assert [d.instrument for d in mind.decisions if d.action == "consult"] == ["advisor"]
    assert mind.consultable() == []                                     # one question at a time
    assert not any(text.startswith("advisor:") for text in perceived)

    server.gate.set()
    advisor._thread.join(10)
    came = mind.take_advice()
    assert [(c["who"], c["answer"], c["answered"]) for c in came] == [("advisor", ANSWER, True)]
    assert f"advisor: {ANSWER}" in perceived                            # marked as its words, never "me:"
    assert not any(text.startswith("me:") and ANSWER in text for text in perceived)
    told = [e for e in mind.session.episodic.episodes if e is not None and e.source == "told"]
    assert [(e.metadata["from"], ANSWER in e.text) for e in told] == [("advisor", True)]   # told, not perceived
    journal = (tmp_path / "journal.txt").read_text()
    assert "why do clouds float?" in journal and ANSWER in journal       # its night reads what it was told
    assert mind.advisors.standing("advisor", mind._advice_domain()).asked == 1
    assert mind.consultable() == ["advisor"] and mind.take_advice() == []


def test_the_advisor_is_sent_the_question_alone_and_cannot_act_or_speak_for_the_being(tiny, tmp_path, server):
    voice = Voice(reply="I am not sure yet.")
    mind, advisor = advised_mind(tiny, tmp_path, server, voice=voice)
    # Nothing reaches it that the policy did not choose: turns that attend and report ask it nothing.
    script(mind, ["attend", "report", "attend", "report"])
    mind.turn("hello", "Owner")
    mind.turn("how are you?", "Owner")
    assert asked(server) == []

    script(mind, ["consult", "report"])
    mind.turn("what is the moon made of?", "Owner")
    advisor._thread.join(10)
    (body,) = asked(server)
    # The question the self composed, after a fixed instruction: no conversation, no memory, no
    # state, no tools, nothing it could act with.
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"] == advising.ROLE
    assert body["messages"][1]["content"].startswith("what is the moon made of?")
    assert set(body) == {"messages", "max_tokens", "temperature", "top_p", "stream"}
    assert "hello" not in json.dumps(body) and "how are you" not in json.dumps(body)
    # It is a consultant that answers later, and nothing else: it cannot word or generate for it.
    assert not hasattr(advisor, "complete") and not hasattr(advisor, "generate_text")

    script(mind, ["attend", "report"])
    reply = mind.turn("tell me", "Owner")                       # its answer is taken in at the turn's start
    assert ANSWER not in reply["reply"] and reply["learned"] == []
    assert all(ANSWER not in prompt for prompt in voice.prompts)        # never handed to the voice to say


def test_the_audit_counts_each_consult_and_who_decides_holds(tiny, tmp_path, server):
    mind, advisor = advised_mind(tiny, tmp_path, server)
    with InstrumentAudit(mind) as audit:
        for question in ("what is rain?", "what is snow?"):
            script(mind, ["consult", "report"])
            mind.turn(question, "Owner")
            advisor._thread.join(10)
            mind.take_advice()
    result = who_decides(audit.turns)
    assert result["verdict"] == HOLDS and result["licensed_calls"] == 2 and result["unlicensed_calls"] == 0
    assert len(asked(server)) == 2 and advisor.asked == 2
    # A question sent by code, not chosen by the policy, is caught: the audit sees ``submit``.
    with InstrumentAudit(mind) as audit:
        advisor.submit("asked by code")
        advisor._thread.join(10)
    assert who_decides(audit.turns)["verdict"] == VIOLATED


def test_each_consultation_is_an_advice_row_its_words_sealed(tiny, tmp_path, server):
    from brain.research.record import FORGOTTEN, PERSONAL, ResearchRecord, erase, rows, verify

    record = ResearchRecord(tmp_path / "research")

    class Capture:
        def write(self, kind, data=None, who="", tick=None):
            return record.event(kind, data or {}, who=who, tick=tick)

    mind, advisor = advised_mind(tiny, tmp_path, server)
    advisor.research = Capture()
    advisor.tick = 41
    server.delay = 0.2
    script(mind, ["consult", "report"])
    mind.turn("what makes thunder?", "Owner")
    advisor._thread.join(10)
    mind.take_advice()
    record._sync(force=True)
    (row,) = [r for r in rows(tmp_path / "research") if r["kind"] == "advice"]
    data = row["data"]
    assert row["who"] == "entity" and row["tick"] == 41
    assert data["advisor"] == "advisor" and data["answered"] is True and data["seconds"] >= 0.2
    assert data["text"].startswith("what makes thunder?") and data["reply"] == ANSWER
    assert data["tokens"] == {"read": 61, "written": 17} and data["model"] == "Qwen3.5-35B-A3B"
    assert isinstance(data["asked"], float) and data["chars"] == len(ANSWER)
    assert {"text", "reply"} <= set(PERSONAL) and {"text", "reply"} <= set(row["salt"])   # sealed, as words are
    changed = record.rewrite_rows(lambda r: r["kind"] == "advice" and bool(erase(r, ["text", "reply"])))
    record.close()
    (row,) = [r for r in rows(tmp_path / "research") if r["kind"] == "advice"]
    assert changed == 1 and row["data"]["reply"] == FORGOTTEN and verify(tmp_path / "research").ok


# ------------------------------------------------------------------ unavailable
def test_an_absent_advisor_is_unavailable_and_not_offered_again_for_a_while(tiny, tmp_path):
    import socket

    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    port = closed.getsockname()[1]
    closed.close()                                                      # nothing listens there
    now = [1000.0]
    advisor = advising.Advisor(advising.LlamaServer(f"http://127.0.0.1:{port}", timeout=2.0),
                               research=Record(), clock=lambda: now[0], log=lambda text: None)
    mind = Mind(make_session(tiny), Instruments(consultants={"advisor": advisor}),
                ToolBox(workspace=tmp_path / "workspace"), journal=tmp_path / "journal.txt", explore=False)
    perceived = heard_by(mind)
    script(mind, ["consult", "report"])
    result = mind.turn("are you there?", "Owner")                       # the life goes on
    assert result["reply"] is not None
    advisor._thread.join(10)
    (came,) = mind.take_advice()
    assert not came["answered"] and "could not be reached" in advisor.reason
    assert any(text.startswith("(the advisor did not answer: its server could not be reached") for text in perceived)
    (row,) = advisor.research.rows
    assert row["kind"] == "advice" and row["data"]["answered"] is False and "reached" in row["data"]["reason"]
    assert not advisor.available and mind.consultable() == [] and not mind._feasible()[2]   # consult masked
    assert advisor.submit("again?") == {"unavailable": advisor.unavailable_reason()}
    now[0] += advising.RETRY_SECONDS
    assert advisor.available and mind.consultable() == ["advisor"]       # tried again after a while


def test_a_slow_advisor_times_out_and_a_closing_life_writes_its_row(tiny, tmp_path, server):
    server.delay = 3.0
    slow = advising.Advisor(advising.LlamaServer(url(server), timeout=0.5), research=Record(), log=lambda t: None)
    assert slow.submit("take your time") == {"pending": True}
    slow._thread.join(10)
    (came,) = slow.collect()
    assert not came["answered"] and "did not answer within" in came["reason"]
    # A question still under way when its life closes is written as unanswered, never left out.
    server.delay, server.gate = 0.0, threading.Event()
    late = advising.Advisor(advising.LlamaServer(url(server)), research=Record(), log=lambda t: None)
    late.submit("one more")
    late.close(timeout=0.2)
    server.gate.set()
    late._thread.join(10)
    assert late.collect() == []                                         # its late answer is not taken twice
    (row,) = late.research.rows
    assert row["data"]["answered"] is False and "before its life closed" in row["data"]["reason"]
    # Its health, as ./hbp check asks it: loading is not up.
    server.loading = True
    assert advising.LlamaServer(url(server)).healthy()[0] is False
    server.loading = False
    assert advising.LlamaServer(url(server)).healthy() == (True, "")


def test_only_its_own_kind_of_address_is_taken():
    assert advising.check_url("http://advisor:8090") == "http://advisor:8090"
    assert advising.check_url("http://advisor") == "http://advisor:8090"
    for bad in ("https://advisor:8090", "http://advisor:8090/v1", "http://u:p@advisor:8090", "advisor:8090", ""):
        with pytest.raises(ValueError):
            advising.check_url(bad)
    assert load_instrument("advisor:ftp://x", "cpu") is None                # said, not fatal


def test_a_life_goes_on_ticking_while_its_advisor_answers(tmp_path, server):
    import test_cpu_life

    from brain.embodiment.addressee import Addressee  # noqa: F401 — the life's own imports load

    server.gate.clear()
    living = test_cpu_life._living(tmp_path, test_cpu_life.donor_cfg(), "--consult", f"advisor:{url(server)}",
                                   "--lockstep")
    try:
        advisor = living.mind.instruments.consultants["advisor"]
        advisor.log = lambda text: None
        script(living.mind, ["consult", "report"])
        living.mind.turn("why is the sky blue?", "Owner")
        assert advisor.busy
        living.run(3)                                                   # the world does not wait for it
        assert living.timing["ticks"] == 3 and advisor.busy
        server.gate.set()
        advisor._thread.join(10)
        living.run(1)                                                   # taken in on the life's next tick
        assert not advisor.busy and advisor.answered == 1
        assert living.mind.advisors.standing("advisor", living.mind._advice_domain()).asked == 1
    finally:
        server.gate.set()
        living.close()


# ------------------------------------------------------------------ fit: size, place, speed
def test_its_size_and_speed_are_counted_from_its_published_shape():
    counts = machines.advisor_counts("Qwen/Qwen3.5-35B-A3B")
    # The text model as llama.cpp converts it; the repository counts 35.95B with its vision tower
    # (0.45B) and its multi-token-prediction layer (0.84B), which the conversion leaves out.
    assert counts["total"] == 34_660_610_688 and 2.9e9 < counts["active"] < 3.0e9
    assert counts["kv_bytes_per_token"] == 10 * 2 * 2 * 256 * 2                # 10 full-attention layers
    assert 21.0 < machines.advisor_gguf_gb() < 21.3 and 22.0 < machines.advisor_gb() < 23.0
    dense = machines.advisor_counts("Qwen/Qwen3.5-27B")
    assert dense["experts"] == 0 and dense["active"] > 8 * counts["active"]
    owner = fit.parse_spec(OWNER).cpu
    moe = speed.advisor_speed(owner, 6, counts["active"])
    slow = speed.advisor_speed(owner, 6, dense["active"])
    assert 8 <= moe["tokens_per_second"] <= 30 and moe["answer_seconds"] < 40 and moe["how"] == "estimated"
    assert slow["answer_seconds"] > 5 * moe["answer_seconds"]               # why the mixture of experts
    bench = [{"n_prompt": 200, "n_gen": 0, "avg_ts": 52.0, "n_threads": 6},
             {"n_prompt": 0, "n_gen": 64, "avg_ts": 11.5, "n_threads": 6}]
    measured = speed.advisor_measured(bench)
    assert measured["how"] == "measured" and measured["tokens_per_second"] == 11.5
    assert measured["answer_seconds"] == round(200 / 52.0 + 160 / 11.5, 1) and speed.advisor_measured([]) is None


def test_fit_puts_the_advisor_on_the_pcs_cpu_and_the_whole_machine_fits():
    owner, laptop = fit.parse_spec(OWNER), fit.parse_spec("laptop=2060")
    placement = fit.place([owner, laptop])
    advisor = placement.advisor
    # The 1080 is the brain's, the 1070 the world's (6.0 of its 7.2 GB): no card has room.
    assert advisor["machine"] == "owner" and advisor["card"] == "cpu" and advisor["threads"] == 6
    assert "advisor" in placement.cpu_roles["owner"] and advisor["speed"]["how"] == "estimated"
    lines = "\n".join(fit.placement_lines([owner, laptop], placement))
    assert "the advisor: Qwen3.5-35B-A3B (Q4_K_M) on its CPU, 6 threads, 22.4 GB of RAM" in lines
    request = fit.request([owner, laptop], placement)
    where = fit._where(request)
    row = fit._count(fit.new_life("small-donor"), "small-donor", owner, [], where["roles"], "8bit", True,
                     **{k: v for k, v in where.items() if k != "roles"})
    neighbours = row["neighbours_gb"]
    assert any("speech recogniser" in k for k in neighbours) and any("household" in k for k in neighbours)
    assert any("advisor" in k for k in neighbours)
    # Brain, advisor, recogniser and household models in 128 GB: by day and by night all resident
    # (the advisor is consulted at night too); the whole brain trains.
    assert row["fits"] and row["night"]["mode"] == "whole"
    assert row["day_gb"] + 0 < 128 * 2**30 / 1e9 * 0.9 and "advisor's weights" in row["day_counts"]
    assert any("advisor's weights" in k for k in neighbours) and row["night_gb"] < 128 * 2**30 / 1e9
    plan = hbp.placement_from_fit({"machines": [owner.as_dict(), laptop.as_dict()],
                                   "placement": placement.as_dict()}, "small-donor")
    assert plan["roles"]["advisor"] == {"machine": "owner", "card": "cpu", "threads": 6}
    assert "  advisor: owner, its CPU, 6 threads" in hbp.plan_lines(plan)
    spark = fit.place([fit.parse_spec("spark")])
    assert not spark.advisor and "holds only what is trained" in spark.unplaced["advisor"]


def test_the_plan_keeps_the_advisor_beside_the_brain():
    from brain import placement as P
    from brain.console.preview import part_gb

    owner, laptop = fit.parse_spec(OWNER), fit.parse_spec("laptop=2060")
    plan = P.from_fit({"machines": [owner.as_dict(), laptop.as_dict()],
                       "placement": fit.place([owner, laptop]).as_dict()}, "small-donor")
    assert "advisor" in P.PARTS and P.SERVICES["advisor"] == ("advisor",) and not P.check(plan)
    assert P.check(dict(plan, roles=dict(plan["roles"], advisor={"machine": "owner", "card": "cpu", "threads": 0})))
    # Only the life reaches it, on their own network: it runs where the brain is held, never on a Spark.
    with pytest.raises(P.PlanError, match="where the brain is held"):
        P.assign(plan, "advisor", laptop.as_dict(), None)
    with pytest.raises(P.PlanError, match="only what is trained"):
        P.assign(plan, "advisor", dict(fit.parse_spec("spark").as_dict(), name="owner"), None)
    moved = P.assign(plan, "advisor", owner.as_dict(), 1)              # the 1070, beside the world: said possible
    assert moved["roles"]["advisor"]["card"] == "1" and P.card_pins(moved, {"owner"})["advisor"] == "1"
    assert "advisor" not in P.card_pins(plan, {"owner"})                 # on the CPU: nothing to pin
    # The console's machines section counts what it holds: whole in RAM, or its layers on a card.
    assert part_gb("advisor", None) == 22.4 and 3.0 < part_gb("advisor", {"memory": 8e9, "capability": "6.1"}) < 3.6


def test_a_card_with_room_takes_its_layers_and_leaves_its_experts_in_ram():
    # The brain on one 1080 Ti, the world on the other with room to spare, a helper on each 1080.
    roomy = fit.parse_spec("pc=cpu:128gb+1080ti+1080ti+1080+1080+1080:12x2.7avx2")
    placement = fit.place([roomy])
    advisor = placement.advisor
    assert placement.cards["pc"]["1"] == ["world", "advisor"] and advisor["card"] == "1"
    assert 3.0 < advisor["card_gb"] < 3.6 and advisor["ram_gb"] < machines.advisor_gb()
    assert placement.loads["pc:1"]["fits"] and "advisor" not in placement.cpu_roles.get("pc", [])
    plan = hbp.placement_from_fit({"machines": [roomy.as_dict()], "placement": placement.as_dict()}, "small-donor")
    assert plan["roles"]["advisor"] == {"machine": "pc", "card": "1", "image": "pascal", "threads": 6}


# ------------------------------------------------------------------ ./hbp
def owner_cfg(tmp_path, monkeypatch, card="cpu"):
    """The owner's PC's settings with a plan that puts the advisor on its CPU (or ``card``)."""
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")
    home = tmp_path / "hbp"
    cfg = _cfg("all", spark={"address": "owner"})
    owner = fit.parse_spec(OWNER)
    result = {"machines": [owner.as_dict()], "placement": fit.place([owner]).as_dict()}
    plan = hbp.placement_from_fit(result, "small-donor")
    if card != "cpu":
        plan["roles"]["advisor"].update(card=card)
    hbp.save_placement(home, plan)
    cfg["placement"] = hbp.load_placement(home)
    cfg["_home"] = str(home)
    return cfg, home


def test_compose_runs_the_advisor_pinned_and_alone_with_the_life(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    import test_wiring
    import yaml

    cfg, home = owner_cfg(tmp_path, monkeypatch)
    assert hbp.advisor_here(cfg) and "advisor" in hbp.role_profiles(cfg) and "advisor" in cfg["nets"]
    deployed = test_wiring.render(cfg, home)
    service = deployed["services"]["advisor"]
    images = machines.ADVISOR_RUNTIME["images"]
    assert service["image"] == images["server"] and "@sha256:" in service["image"] and "server-b13719" in service["image"]
    assert list(service["networks"]) == ["advisor"] and service["networks"]["advisor"]["aliases"] == ["advisor"]
    assert service["read_only"] and service["cap_drop"] == ["ALL"] and service["user"] == "10014:10014"
    assert service["cpu_shares"] == 256 and "ports" not in service and "depends_on" not in service
    command = service["command"]
    assert command[0] == "/srv/hbp/models/advisor/Qwen3.5-35B-A3B-Q4_K_M.gguf"
    assert command[command.index("--threads") + 1] == "6" and "--no-webui" in command
    assert command[command.index("--reasoning") + 1] == "off"
    assert not any(word.startswith(("--tools", "--mcp", "--api")) for word in command)
    assert service["volumes"] == {"/srv/hbp/models": {"source": "models", "read_only": True},    # its model, read-only
                                  "/run/hbp-advisor": {"source": "advisor-yield", "read_only": True}}   # the life's word
    assert "advisor" in deployed["services"]["life"]["networks"]               # the life reaches it there
    networks = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text())["networks"]
    assert networks["advisor"]["internal"] is True                             # no route out
    life = (home / "life.env").read_text()
    assert "--consult advisor:http://advisor:8090" in life
    assert deployed["env"]["HBP_ADVISOR_THREADS"] == "6" and deployed["env"]["HBP_NET_ADVISOR"] == cfg["nets"]["advisor"]


def test_on_a_card_the_advisor_runs_llama_cpps_cuda_image_with_its_experts_in_ram(tmp_path, monkeypatch):
    cfg, home = owner_cfg(tmp_path, monkeypatch, card="1")
    overlay = hbp.cards_overlay(cfg)
    entry = overlay["services"]["advisor"]
    devices = entry["deploy"]["resources"]["reservations"]["devices"][0]
    assert devices["device_ids"] == ["1"] and entry["image"] == machines.ADVISOR_RUNTIME["images"]["server-cuda"]
    assert entry["environment"] == {"LLAMA_ARG_N_GPU_LAYERS": "999", "LLAMA_ARG_CPU_MOE": "1"}
    assert hbp.advisor_settings(cfg)["HBP_ADVISOR_IMAGE"] == entry["image"]


def test_fetch_makes_its_model_with_llama_cpps_own_tools(tmp_path, monkeypatch):
    cfg, home = owner_cfg(tmp_path, monkeypatch)
    hbp.save(cfg, home)
    hbp.save_placement(home, cfg["placement"])
    code, ran = _run(tmp_path, monkeypatch, "fetch")
    assert code == 0
    lines = [" ".join(command) for command in ran]
    full = machines.ADVISOR_RUNTIME["images"]["full"]

    def first(*words):
        return next(i for i, line in enumerate(lines) if all(w in line for w in words))

    order = [first("advisor_model.py", "download"), first("docker pull", full),
             first(full, "--convert", "--outtype bf16", "--no-mtp"), first(full, "--quantize", "Q4_K_M"),
             first("advisor_model.py", "inspect"), first(full, "--run-legacy", "The capital of Norway is"),
             first("advisor_model.py", "record"), first("advisor_model.py", "clean")]
    assert order == sorted(order)
    for line in lines:
        if full in line and not line.startswith("docker pull"):          # llama.cpp's tools: no network
            assert "--network none" in line and "@sha256:" in line
    assert any("pull" in line and line.rstrip().endswith("advisor") for line in lines)   # its server image, once


def _gguf(path: Path, architecture: str = "qwen35moe", file_type: int = 15, body: int = 64) -> None:
    """A GGUF header (the spec's layout) with an architecture and a file type, and some bytes."""
    def string(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    pairs = [string("general.architecture") + struct.pack("<I", 8) + string(architecture),
             string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("b"),
             string("general.file_type") + struct.pack("<II", 4, file_type)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + b"".join(pairs) + b"\0" * body)


def test_its_model_is_put_in_place_only_once_verified_and_only_then_its_source_removed(tmp_path, monkeypatch):
    import huggingface_hub

    sys.path.insert(0, str(ROOT / "scripts"))
    import advisor_model

    models = tmp_path / "models"
    folder = str(models / "advisor")
    where = advisor_model.paths(folder=folder, models=str(models))
    source = Path(where["source"])
    source.mkdir(parents=True)
    (source / "model.safetensors").write_bytes(b"\0" * 1000)
    Path(where["bf16"]).parent.mkdir(parents=True, exist_ok=True)
    Path(where["bf16"]).write_bytes(b"\0" * 500)
    removed = []

    class Cache:                                                   # huggingface_hub's own cache, as it is read
        repos = [SimpleNamespace(repo_id=machines.ADVISOR, revisions=[SimpleNamespace(
            commit_hash=machines.ADVISOR_MODELS[machines.ADVISOR]["revision"])])]

        def delete_revisions(self, *revisions):
            def execute():
                removed.extend(revisions)
                import shutil
                shutil.rmtree(source)
            return SimpleNamespace(expected_freed_size=1000, execute=execute)

    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: Cache())
    argv = ["--dir", folder, "--models", str(models)]
    assert advisor_model.main(["status", *argv]) == 0
    assert advisor_model.main(["clean", *argv]) == 1 and source.exists()   # nothing verified: nothing removed

    _gguf(Path(where["part"]), architecture="qwen35")                    # the dense model's: not this one
    assert advisor_model.main(["inspect", where["part"], *argv]) == 1
    assert advisor_model.main(["record", "--sample", "The capital of Norway is Oslo.", *argv]) == 1
    assert not Path(where["gguf"]).exists() and source.exists()

    _gguf(Path(where["part"]))
    assert advisor_model.main(["record", "--sample", "The capital of Norway is Bergen.", *argv]) == 1
    assert advisor_model.main(["record", "--sample", "The capital of Norway is Oslo.", *argv]) == 0
    assert Path(where["gguf"]).exists() and not Path(where["part"]).exists()
    manifest = json.loads(Path(where["manifest"]).read_text())
    assert manifest["verified"] and manifest["header"]["architecture"] == "qwen35moe"
    assert manifest["revision"] == machines.ADVISOR_MODELS[machines.ADVISOR]["revision"]
    assert manifest["llama_cpp"]["release"] == "b13719" and len(manifest["sha256"]) == 64
    assert advisor_model.status(machines.ADVISOR, machines.ADVISOR_QUANT, where)["verified"]

    assert advisor_model.main(["clean", *argv]) == 0
    assert not source.exists() and not Path(where["bf16"]).exists() and Path(where["gguf"]).exists()
    assert removed == [machines.ADVISOR_MODELS[machines.ADVISOR]["revision"]]
    assert json.loads(Path(where["manifest"]).read_text())["source_removed"]
    Path(where["gguf"]).write_bytes(b"GGUF")                              # damaged since: said
    assert not advisor_model.status(machines.ADVISOR, machines.ADVISOR_QUANT, where)["verified"]


def test_check_and_measure_ask_for_the_advisor(tmp_path, monkeypatch):
    cfg, home = owner_cfg(tmp_path, monkeypatch)
    report = hbp.Report()
    hbp.check_advisor(cfg, home, hbp.Docker(dry=True), report)
    names = [name for name, _, _ in report.rows]
    assert names[:3] == ["advisor's image", "advisor's model", "advisor"]
    assert hbp.life_network_row(cfg, ["hbp_advisor", "hbp_life"], True)[0]
    assert not hbp.life_network_row(cfg, ["hbp_life", "hbp_web"], True)[0]

    class Bench(hbp.Docker):
        def run(self, command, check=True, input=None, capture=False, cwd=None):
            self.ran.append(list(command))
            if "--bench" in command:
                return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
                    [{"n_prompt": 200, "n_gen": 0, "avg_ts": 48.0, "n_threads": 6},
                     {"n_prompt": 0, "n_gen": 64, "avg_ts": 12.0, "n_threads": 6}]))
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"verified": True}))

    docker = Bench()
    measured = hbp.measure_advisor(cfg, docker, {"machine": "owner", "threads": 6})
    assert measured["how"] == "measured" and measured["tokens_per_second"] == 12.0
    bench = next(c for c in docker.ran if "--bench" in c)
    assert "--network" in bench and bench[bench.index("-t") + 1] == "6" and machines.ADVISOR_RUNTIME[
        "images"]["full"] in bench
