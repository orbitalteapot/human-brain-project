"""Aux brains: small models on the owner's phones and CPU-only PCs, consulted by the self.

No llama.cpp or Ollama server exists here, so each is a fake on 127.0.0.1 written to the
documented request and response shapes (``brain/distributed/auxbrain.py``). A worker started
with ``aux`` relays ``complete`` tasks to them: text in, text out; a URL that is not
this device's loopback address stops it from starting; an undeclared name, an oversize
prompt or answer, and a charging-only phone on battery are refused; ``build_mind`` with
the connected aux brains gets one consultant per brain, named ``<device>/<NAME>``, and
the Mind records which it asked; an aux brain whose device goes away answers nothing at
once and answers again when it is back; and the worker's side imports with torch
blocked.
"""

from __future__ import annotations

import json
import shutil
import ssl
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_distributed_cluster import _Stub, make_cluster, wait_for  # noqa: E402
from test_interfaces_mind import make_session  # noqa: E402
from test_mind_round2 import favour, tiny  # noqa: E402,F401

import brain.remote as remote  # noqa: E402
from brain.distributed import auxbrain as aux, cli, tasks  # noqa: E402
from brain.distributed.coordinator import RemoteTaskError  # noqa: E402
from brain.distributed.limits import Limits  # noqa: E402
from brain.distributed.worker import Worker  # noqa: E402

pytestmark = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False),
                                reason="TLS-PSK needs Python 3.13+")

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "brain" / "distributed"


# ------------------------------------------------------------- fake servers
class _Fake(BaseHTTPRequestHandler):
    """Shared plumbing: JSON in, JSON out, every request kept on the server."""

    def log_message(self, *args):
        pass

    def _json(self, code, value):
        raw = json.dumps(value).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")


class LlamaCpp(_Fake):
    """llama.cpp's ``llama-server``: /health, /props, /completion."""

    def do_GET(self):
        server = self.server
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/props":
            self._json(200, {"model_path": "/sdcard/models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
                             "default_generation_settings": {"n_ctx": 4096},
                             "total_slots": 1})
        else:
            server.seen.append(("GET", self.path, None))
            self._json(404, {"error": "not found"})

    def do_POST(self):
        server = self.server
        body = self._body()
        server.seen.append(("POST", self.path, body))
        if self.path != "/completion":
            self._json(404, {"error": "not found"})
            return
        if server.delay:
            time.sleep(server.delay)
        if server.redirect:
            self.send_response(302)
            self.send_header("Location", "http://192.0.2.1/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        content = server.answer if not server.huge else "x" * (2 << 20)
        self._json(200, {"content": content, "stop": True,
                         "tokens_predicted": len(content.split()),
                         "generation_settings": {"n_predict": body.get("n_predict")}})


class Ollama(_Fake):
    """Ollama: /api/tags and /api/generate."""

    def do_GET(self):
        if self.path == "/api/tags":
            self._json(200, {"models": [{
                "name": "qwen2.5:1.5b", "model": "qwen2.5:1.5b", "size": 986_000_000,
                "details": {"parameter_size": "1.5B", "quantization_level": "Q4_K_M"}}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        server = self.server
        body = self._body()
        server.seen.append(("POST", self.path, body))
        if self.path != "/api/generate":
            self._json(404, {"error": "not found"})
            return
        if body.get("model") != "qwen2.5:1.5b":
            self._json(404, {"error": f"model '{body.get('model')}' not found"})
            return
        self._json(200, {"model": body["model"], "response": server.answer, "done": True,
                         "eval_count": len(server.answer.split()), "context": [1, 2, 3]})


def serve(handler, answer):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    server.seen, server.answer = [], answer
    server.delay, server.huge, server.redirect = 0.0, False, False
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05},
                     daemon=True).start()
    return server


@pytest.fixture
def llama():
    server = serve(LlamaCpp, "Oslo is the capital of Norway.")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def ollama():
    server = serve(Ollama, "Paris.")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def cluster(tmp_path):
    made = make_cluster(tmp_path)
    previous = remote.use(made.coordinator)
    yield made
    remote.use(previous)
    for worker in made.workers:
        worker.stop(timeout=2)
    made.coordinator.stop()


def specs(llama, ollama):
    return [f"tiny=llamacpp:http://127.0.0.1:{llama.server_port}",
            f"small=ollama:qwen2.5:1.5b@http://localhost:{ollama.server_port}"]


# ----------------------------------------------------------------- the spec
def test_specs_parse_and_only_loopback_is_accepted():
    spec = aux.parse_aux("tiny=llamacpp:http://127.0.0.1:8081")
    assert (spec.name, spec.backend, spec.host, spec.port) == ("tiny", "llamacpp",
                                                               "127.0.0.1", 8081)
    assert aux.parse_aux("q=ollama:qwen2.5:1.5b").port == 11434         # default address
    assert aux.parse_aux("q=ollama:hf.co/org/m:Q4_K_M@http://[::1]:9").host == "::1"
    assert aux.parse_aux("q=llamacpp:http://localhost").port == 8080
    for bad in ("tiny=llamacpp:http://10.0.0.5:8080",          # another machine
                "tiny=llamacpp:http://192.168.1.20:8080",
                "tiny=llamacpp:http://example.com:8080",        # the internet
                "tiny=llamacpp:http://0.0.0.0:8080",
                "tiny=llamacpp:http://127.0.0.2:8080",          # loopback, but not named
                "tiny=llamacpp:https://127.0.0.1:8080",         # http only
                "tiny=llamacpp:http://user:pw@127.0.0.1:8080",
                "tiny=llamacpp:http://127.0.0.1:8080/completion",
                "tiny=llamacpp:http://127.0.0.1:8080/?x=1",
                "q=ollama:qwen@http://evil.example:11434",
                "tiny=vllm:http://127.0.0.1:8000", "a/b=llamacpp:http://127.0.0.1:1",
                "=llamacpp:http://127.0.0.1:1", "tiny", "q=ollama:"):
        with pytest.raises(ValueError):
            aux.parse_aux(bad)
    # Resolved, and every address checked; requests go to the address found now.
    assert aux.loopback_address("localhost", 80) in ("127.0.0.1", "::1")
    with pytest.raises(ValueError):
        aux.AuxBrain(aux.AuxSpec("x", "llamacpp", "192.0.2.1", 80))   # built by hand
    with pytest.raises(ValueError, match="twice"):
        aux.AuxBrains(["a=llamacpp:http://127.0.0.1:1", "a=ollama:m"])


def test_a_non_loopback_url_stops_the_worker_at_startup(cluster, tmp_path, capsys):
    device, code = cluster.pair("phone")
    with pytest.raises(ValueError, match="127.0.0.1, ::1 or localhost"):
        Worker(code, coordinator=cluster.coordinator.address, workdir=tmp_path / "w",
               aux=["tiny=llamacpp:http://192.0.2.7:8080"])
    status = cli.main(["worker", "--join", code, "--coordinator",
                       "%s:%d" % cluster.coordinator.address,
                       "--aux", "tiny=ollama:qwen@http://example.com:11434"])
    assert status == 2 and "localhost" in capsys.readouterr().err
    assert device.id not in cluster.coordinator.sessions


# ------------------------------------------------------------ the worker side
def test_a_worker_hosts_llamacpp_and_ollama_aux_brains(cluster, llama, ollama):
    phone = cluster.add("phone", aux=specs(llama, ollama),
                        limits=Limits(max_cpu=0.5, models=[]))
    session = cluster.coordinator.sessions[phone.device.id]
    assert "complete" in session.kinds and session.limits.aux == ["small", "tiny"]
    found = {a["name"]: a for a in cluster.coordinator.aux_brains()}
    assert found["tiny"]["backend"] == "llamacpp" and found["tiny"]["healthy"] is True
    assert found["tiny"]["model"] == "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    assert found["small"]["backend"] == "ollama" and found["small"]["healthy"] is True
    assert found["small"]["model"].startswith("qwen2.5:1.5b (1.5B Q4_K_M")
    assert {a["device"] for a in found.values()} == {"phone"}

    future = cluster.coordinator.submit(
        "complete", {"aux": "tiny", "max_new_tokens": 32, "temperature": 0.2,
                     "top_p": 0.8, "stop": ["\nQuestion:"]},
        "Question: capital of Norway?\nAnswer:".encode("utf-8"))
    result = future.result(timeout=10)
    assert result.body.decode("utf-8") == "Oslo is the capital of Norway."
    assert result.meta["aux"] == "tiny" and result.meta["backend"] == "llamacpp"
    method, path, body = llama.seen[-1]
    assert (method, path) == ("POST", "/completion")
    assert body == {"prompt": "Question: capital of Norway?\nAnswer:", "n_predict": 32,
                    "temperature": 0.2, "top_p": 0.8, "stop": ["\nQuestion:"]}

    result = cluster.coordinator.submit("complete", {"aux": "small", "max_new_tokens": 9},
                                        b"Capital of France?").result(timeout=10)
    assert result.body == b"Paris." and result.meta["tokens"] == 1
    method, path, body = ollama.seen[-1]
    assert (method, path) == ("POST", "/api/generate")
    assert body["model"] == "qwen2.5:1.5b" and body["stream"] is False
    assert body["prompt"] == "Capital of France?"
    options = body["options"]
    assert options["num_predict"] == 9 and options["temperature"] == 0.4
    assert options["top_p"] == 0.9
    assert options["num_thread"] == Limits(max_cpu=0.5).threads(phone.capabilities["cpu_cores"])


def test_an_undeclared_aux_brain_is_refused(cluster, llama):
    plain = cluster.add("cpu-pc")                                  # declared none
    phone = cluster.add("phone", aux=[f"tiny=llamacpp:http://127.0.0.1:{llama.server_port}"])
    sessions = cluster.coordinator.sessions
    assert "complete" not in sessions[plain.device.id].kinds
    assert cluster.coordinator.capable("complete", {"aux": "tiny"}) == ["phone"]
    assert cluster.coordinator.capable("complete", {"aux": "other"}) == []

    for worker, reason in ((plain, "has not declared any aux brain"),
                           (phone, "no aux brain named 'other'")):
        stub = _Stub()
        worker._accept_task(stub, {"id": "t-1", "kind": "complete",
                                   "params": {"aux": "other"}}, b"hello")
        assert stub.sent[0][2]["declined"] and reason in stub.sent[0][2]["error"]
    # The handler checks again, against its own limits: a URL cannot be named at all.
    with pytest.raises(tasks.Invalid, match="no aux brain named"):
        tasks.run("complete", {"aux": "other"}, b"hi", Path("."), phone.limits)
    with pytest.raises(tasks.Invalid, match="unknown parameter"):
        tasks.run("complete", {"aux": "tiny", "url": "http://example.com"}, b"hi",
                  Path("."), phone.limits)
    assert all(path != "/completion" for _, path, _ in llama.seen)


def test_oversize_prompts_and_answers_are_refused_and_tokens_are_cut(cluster, llama):
    url = f"http://127.0.0.1:{llama.server_port}"
    phone = cluster.add("phone", aux=[f"tiny=llamacpp:{url}"],
                        aux_options={"max_prompt_bytes": 1024, "max_new_tokens": 64,
                                     "max_response_bytes": 64 * 1024})
    coordinator = cluster.coordinator
    with pytest.raises(RemoteTaskError, match="exceeds this aux brain's 1,024"):
        coordinator.submit("complete", {"aux": "tiny"}, b"x" * 2000).result(timeout=10)
    assert phone.completed == 0

    result = coordinator.submit("complete", {"aux": "tiny", "max_new_tokens": 4000},
                                b"hi").result(timeout=10)
    assert llama.seen[-1][2]["n_predict"] == 64 and result.meta["cut"] is True

    llama.huge = True                       # a 2 MiB answer against a 64 KiB limit
    started = time.monotonic()
    with pytest.raises(RemoteTaskError, match="answered more than 65,536 bytes|limit"):
        coordinator.submit("complete", {"aux": "tiny"}, b"hi").result(timeout=10)
    assert time.monotonic() - started < 5      # refused once, permanently: not retried
    llama.huge, llama.redirect = False, True   # a redirect is not followed
    with pytest.raises(RemoteTaskError, match="HTTP 302"):
        coordinator.submit("complete", {"aux": "tiny"}, b"hi").result(timeout=10)
    assert not any("elsewhere" in str(entry) for entry in llama.seen)
    for bad in ({"aux": "tiny", "temperature": 5.0}, {"aux": "tiny", "stop": ["x"] * 9},
                {"aux": "tiny", "max_new_tokens": 0}):
        with pytest.raises(RemoteTaskError):
            coordinator.submit("complete", bad, b"hi").result(timeout=10)


def test_a_charging_only_phone_declines_on_battery_and_answers_when_plugged(
        cluster, llama, capsys):
    power = {"present": True, "charging": False, "percent": 40}
    phone = cluster.add("phone", power=lambda: dict(power), power_interval=0,
                        limits=Limits(max_cpu=1.0, charging_only=True),
                        aux=[f"tiny=llamacpp:http://127.0.0.1:{llama.server_port}"])
    stub = _Stub()
    phone._accept_task(stub, {"id": "t-1", "kind": "complete",
                              "params": {"aux": "tiny"}}, b"hi")
    assert stub.sent[0][2]["declined"]
    assert "charging-only, and the device is not charging" in stub.sent[0][2]["error"]

    brain = remote.RemoteAuxBrain("phone", "tiny", coordinator=cluster.coordinator)
    assert not brain.available
    started = time.monotonic()
    assert brain.complete("Question: hi?\nAnswer:") == ""
    assert time.monotonic() - started < 1.0
    assert "phone/tiny" in capsys.readouterr().out and brain.missed == 1

    power["charging"] = True
    assert wait_for(lambda: brain.available, timeout=5)
    assert brain.complete("Question: hi?\nAnswer:") == "Oslo is the capital of Norway."
    assert "is back on phone" in capsys.readouterr().out
    assert llama.seen[-1][2]["stop"] == ["\nQuestion:"]


# ------------------------------------------------------------ the self's side
def test_build_mind_with_aux_gets_one_consultant_per_aux_brain(
        cluster, llama, ollama, tiny, tmp_path):
    from brain.agency.build import build_mind, load_instrument

    cluster.add("phone", aux=specs(llama, ollama))
    cluster.add("cpu-pc")                                         # no aux brain
    consult = remote.with_aux(["remote:phone:aux:tiny"], True, wait=2.0)
    assert consult == ["remote:phone:aux:tiny", "remote:phone:aux:small"]
    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt",
                      consult=consult, workspace=tmp_path / "workspace", journal=None,
                      loader=load_instrument)
    assert set(mind.instruments.consultants) == {"phone/tiny", "phone/small"}
    assert all(c.remote for c in mind.instruments.consultants.values())

    mind.explore = False
    favour(mind, consult=6.0, attend=-6.0, ask=-6.0, use_tool=-6.0, replay=-6.0,
           report=-6.0)
    for _ in range(3):
        mind.turn("what is the capital of norway?")
    consults = [d for d in mind.decisions if d.action == "consult"]
    assert {d.instrument for d in consults} == {"phone/tiny", "phone/small"}
    asked = {path for server in (llama, ollama) for _, path, _ in server.seen}
    assert {"/completion", "/api/generate"} <= asked
    assert mind.advisors.standing("phone/tiny", mind._advice_domain()).asked >= 1


def test_entry_points_offer_aux_brains_with_one_flag():
    for script in ("talk.py", "chat.py", "live.py"):
        source = (ROOT / script).read_text(encoding="utf-8")
        assert '"--aux"' in source and "with_aux(" in source, script
        assert "consult=consult" in source, script


@pytest.mark.parametrize("crash_after", [0.3, 1.0], ids=["idle", "loaded"])
def test_a_vanished_aux_brain_is_quickly_empty_and_comes_back(cluster, llama, capsys, crash_after):
    """``loaded``: the phone goes 0.7 s later, as a machine busy with other work is late to
    everything."""
    url = f"http://127.0.0.1:{llama.server_port}"
    device, code = cluster.pair("phone")
    options = dict(coordinator=cluster.coordinator.address, heartbeat=0.3,
                   gpu_probe=False, power=lambda: {"present": False}, power_interval=0,
                   backoff=(0.1, 0.5), aux=[f"tiny=llamacpp:{url}"])
    first = Worker(code, workdir=cluster.registry.path.parent / "w1", **options).start()
    cluster.workers.append(first)
    assert wait_for(lambda: device.id in cluster.coordinator.sessions)
    brain = remote.remote_instrument("remote:phone:aux:tiny")
    assert isinstance(brain, remote.RemoteAuxBrain) and brain.name == "phone/tiny"
    assert brain.complete("hi") == "Oslo is the capital of Norway."

    first.crash()                                          # the phone is switched off
    assert wait_for(lambda: device.id not in cluster.coordinator.sessions, timeout=5)
    started = time.monotonic()
    assert brain.complete("hi") == ""
    assert time.monotonic() - started < 1.0
    # Mid-request: the answer never comes, and the self is told within the grace period
    # (2 s after the phone went): long before the answer would have come (10 s), however
    # loaded the machine (an answer due at 3 s left 0.4 s to spare).
    llama.delay = 10.0
    second = Worker(code, workdir=cluster.registry.path.parent / "w2", **options).start()
    cluster.workers.append(second)
    assert wait_for(lambda: brain.available, timeout=5)
    threading.Timer(crash_after, second.crash).start()
    started = time.monotonic()
    assert brain.complete("hi") == ""
    assert time.monotonic() - started < 8.0
    llama.delay = 0.0

    third = Worker(code, workdir=cluster.registry.path.parent / "w3", **options).start()
    cluster.workers.append(third)
    assert wait_for(lambda: brain.available, timeout=5)
    assert brain.complete("hi") == "Oslo is the capital of Norway."
    out = capsys.readouterr().out
    assert "!! Remote aux brain phone/tiny" in out and "is back on phone" in out
    assert remote.remote_instrument("remote:auto:aux:tiny") is None      # named by device


# ---------------------------------------------------------------- the phone
def test_the_aux_relay_runs_with_torch_blocked_and_ignores_proxies(tmp_path, llama):
    """Copied to a phone as a top-level package, with no torch, numpy or brain, and a
    proxy in the environment that would take requests off the device: the worker
    imports, and ``complete`` reaches the local server directly."""
    shutil.copytree(PACKAGE, tmp_path / "distributed",
                    ignore=shutil.ignore_patterns("__pycache__"))
    script = textwrap.dedent(f"""
        import json, os, sys
        sys.path.insert(0, {str(tmp_path)!r})
        for blocked in ("torch", "numpy", "brain"):
            sys.modules[blocked] = None
        os.environ["http_proxy"] = os.environ["HTTP_PROXY"] = "http://192.0.2.1:9"
        import distributed.worker, distributed.cli
        from distributed import auxbrain as aux, tasks
        from distributed.limits import Limits
        brains = aux.AuxBrains(["tiny=llamacpp:http://127.0.0.1:{llama.server_port}"],
                               timeout=10)
        health = brains.probe()
        tasks.AUX.set(brains)
        meta, out = tasks.run("complete", {{"aux": "tiny"}}, b"hi", ".",
                              Limits(aux=["tiny"]))
        loaded = [m for m in sys.modules if m.split(".")[0] in ("torch", "numpy", "brain")
                  and sys.modules[m] is not None]
        print(json.dumps({{"text": out.decode(), "healthy": health[0]["healthy"],
                          "loaded": loaded}}))
    """)
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True,
                          text=True, timeout=60, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout.strip().splitlines()[-1])
    assert report == {"text": "Oslo is the capital of Norway.", "healthy": True,
                      "loaded": []}
