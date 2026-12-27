"""The night teacher on a GPU on the owner's machines (``brain/night_teacher.py``): the senses' card
on the laptop is idle at night, so once the day is relived the senses rest, the largest of the family
that fits that card is hosted there by the teacher worker through the distributed layer, the advisor's
model keeps teaching on what is free beside it, and in the morning the teacher lets go before the
senses come back. With stand-ins:

* ``./hbp fit`` places Qwen3.5-2B in 4-bit on the laptop's 2060 by night (the 4B does not fit its
  5.8 GB with margin), the advisor's model on the PC's CPU beside it; the plan, the laptop's teacher
  worker, the life's settings and the console say so;
* the worker's model cache lets its models go when asked (``release_models``) or when idle;
* the feature hosts let their encoders go and serve them again, held to the same fingerprints
  (real hosts, stand-in encoders);
* the two teachers together: the advisor where its limit allows, else the host; the morning lets the
  host go before the senses wake.
"""

from __future__ import annotations

import concurrent.futures
import ssl
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain import night_teacher as nt  # noqa: E402

OWNER = ("owner=cpu:128gb+1080+1070:12x2.7avx", "laptop=2060")


def owners_plan():
    from brain import placement as P
    from brain.growth import fit

    machines = [fit.parse_spec(s) for s in OWNER]
    placement = fit.place(machines)
    plan = P.from_fit({"machines": [m.as_dict() for m in machines], "placement": placement.as_dict()}, "small-donor")
    return machines, placement, plan


# ------------------------------------------------------------------ fit, the plan, ./hbp, the console
def test_fit_hosts_the_largest_teacher_that_fits_the_laptops_card_by_night():
    from brain import placement as P
    from brain import teachers
    from brain.growth import fit

    machines, placement, plan = owners_plan()
    night = placement.night_teacher
    assert night["kind"] == "host" and night["machine"] == "laptop" and night["card"] == "0"
    assert night["model"] == "Qwen/Qwen3.5-2B" and night["night_only"]
    four = next(m for m in teachers.FAMILY if m.name == "Qwen/Qwen3.5-4B")
    assert teachers.resident_gb(four, "4bit") > 5.8                                      # the 4B does not fit
    assert night["beside"]["kind"] == "llama" and night["beside"]["card"] == "cpu"     # the advisor beside it
    lines = "\n".join(fit.placement_lines(machines, placement))
    assert "by night, its teacher: Qwen3.5-2B in 4-bit on card 0 of laptop, its senses resting there" in lines
    assert "beside it, the advisor's model on owner's CPU, 6 threads" in lines
    assert P.check(plan) == []
    assert plan["roles"]["teacher"]["machine"] == "laptop" and plan["roles"]["teacher"]["night_only"]
    assert plan["night_teacher"]["beside"]["machine"] == "owner"
    assert P.teacher_worker_args(plan, {"laptop"}) == "--gpu --models Qwen/Qwen3.5-2B --cpu 0.5 --release-after 900"
    assert P.teacher_worker_args(plan, {"owner"}) == ""
    assert P.night_teacher_here(plan, {"owner"})["card"] == "cpu" and P.night_host(plan)["model"] == "Qwen/Qwen3.5-2B"
    moved = P.set_night_teacher(plan, machines[0].as_dict(), None, "owner")
    assert moved["night_teacher"]["kind"] == "host" and moved["night_teacher"]["beside"]["card"] == "cpu"
    assert P.night_host(P.set_night_teacher(plan, None, None)) is None                  # off: neither


def test_hbp_tells_the_life_where_its_teachers_are(tmp_path, monkeypatch):
    from test_advisor import owner_cfg
    from test_hbp import hbp

    cfg, home = owner_cfg(tmp_path, monkeypatch)
    cfg["placement"] = owners_plan()[2]
    env = hbp.life_env(cfg)
    assert env["HBP_NIGHT_TEACHER_HOST"] == "remote:auto:Qwen/Qwen3.5-2B" and env["HBP_NIGHT_SENSES_REST"] == "1"
    assert env["HBP_NIGHT_TEACHER"].startswith("llama:http://night-teacher:")


def test_the_console_shows_both_by_night():
    from brain.console import views

    machines, _, plan = owners_plan()
    view = views.machines_view({"plan": plan, "fit_machines": [
        dict(m.as_dict(), source="here" if m.name == "owner" else "enrolled") for m in machines]})
    by_name = {m["name"]: m for m in view["machines"]}
    assert by_name["laptop"]["by_night"].startswith("by night, its teacher: Qwen3.5-2B in 4-bit on card 0 of laptop")
    assert by_name["owner"]["by_night"].startswith("by night, its teacher: the advisor's model on owner's CPU")


# ------------------------------------------------------------------ the worker lets go
def test_the_worker_lets_its_teacher_go_when_asked_or_idle():
    from brain.distributed import models, tasks

    loads = []

    def loader(name, quantize, device):
        loads.append(name)
        return SimpleNamespace(name=name)
    now = [0.0]
    cache = models.ModelHost(loader=loader, idle_release=900, clock=lambda: now[0])
    cache.get("Qwen/Qwen3.5-2B", "4bit", "gpu")
    now[0] = 899.0
    assert cache.release_idle() == [] and cache.names() == ["Qwen/Qwen3.5-2B"]
    now[0] = 900.0
    assert cache.release_idle() == ["Qwen/Qwen3.5-2B"] and cache.names() == []
    cache.get("Qwen/Qwen3.5-2B", "4bit", "gpu")                      # the next night: loaded again
    assert loads == ["Qwen/Qwen3.5-2B"] * 2
    token = tasks.MODELS.set(cache)
    try:
        meta, body = tasks.get("release_models").handler({}, b"", Path("."), None)
    finally:
        tasks.MODELS.reset(token)
    assert meta == {"released": ["Qwen/Qwen3.5-2B"]} and body == b"" and cache.names() == []
    held = models.ModelHost(loader=loader)
    held.get("Qwen/Qwen3.5-2B", "4bit", "gpu")
    assert held.release_idle() == []                                  # never idle-released by default


# ------------------------------------------------------------------ the senses rest and wake
@pytest.fixture
def hosts(tmp_path, video_file):
    if not getattr(ssl, "HAS_PSK", False):
        pytest.skip("TLS-PSK needs Python 3.13+")
    from test_feature_servers import Hosts

    made = Hosts(tmp_path, video_file)
    yield made
    made.close()


def test_the_senses_rest_and_wake_on_real_hosts(hosts):
    from test_feature_servers import wait_for

    from brain.regions.sources import HostFeatures

    pool = hosts.pool()
    hosts.spawn("laptop")
    try:
        assert hosts.serving(pool, 1)
        said = []
        source = HostFeatures(pool, log=said.append)
        assert wait_for(lambda: bool(source.digests()), 60)
        before = source.digests()
        source.rest()
        assert pool.specs == {} and source.resting is not None
        assert wait_for(lambda: not any(w.ready for w in pool.workers.values() if not w.gone), 60)
        assert source.rest() == []                                        # once
        order = []

        class Night:
            def release(self):
                order.append("teacher let go" if source.resting is not None else "too late")
                return ["Qwen/Qwen3.5-2B"]
        assert nt.wake_senses(source, Night()) and order == ["teacher let go"]
        assert hosts.serving(pool, 1) and source.resting is None
        assert wait_for(lambda: source.digests() == before, 60)          # the very encoders it had
        assert any("resting for the night" in line for line in said) and any("awake" in line for line in said)
        assert nt.wake_senses(source, Night()) is False                   # awake already
    finally:
        pool.stop()


def test_rest_senses_follows_the_plan(monkeypatch):
    class Source:
        rested = 0

        def rest(self):
            self.rested += 1
    source = Source()
    monkeypatch.delenv(nt.REST_ENV, raising=False)
    assert not nt.rest_senses(source) and source.rested == 0
    monkeypatch.setenv(nt.REST_ENV, "1")
    assert nt.rest_senses(source) and source.rested == 1


# ------------------------------------------------------------------ the two teachers together
class Core:
    """A teacher's core, stand-in: answers ``name`` at once, or None when ``refuses``."""

    remote = True

    def __init__(self, name, refuses=lambda: False):
        self.name, self.refuses = name, refuses
        self.observed, self.released = [], 0
        self.model = name

    def request(self, tokens, k, temperature, subvocab=None):
        future = concurrent.futures.Future()
        future.set_result(None if self.refuses() else {"from": self.name})
        return future

    def wait(self, future):
        return future.result()

    def cancel(self, future):
        future.cancel()

    def observe_step(self, kind, seconds, taught):
        self.observed.append(taught)

    def release(self):
        self.released += 1
        return [self.name]


class Teacher:
    ready = True

    def __init__(self, core):
        self.core = core

    def agrees_with(self, student):
        return True

    def describe(self):                 # as a LanguageTeacher: its core says
        return self.core.describe() if hasattr(self.core, "describe") else self.core.name


def test_the_advisor_teaches_where_its_limit_allows_and_the_host_every_other_step():
    allowed = [True, False, False, True]
    advisor = Core("advisor", refuses=lambda: not allowed.pop(0))
    host = Core("host")
    choir = nt.Choir(Teacher(host), Teacher(advisor))
    got = []
    for _ in range(4):
        future = choir.request(None, 64, 2.0)
        got.append(choir.wait(future)["from"])
        choir.observe_step("text", 1.0, True)
    assert got == ["advisor", "host", "host", "advisor"] and choir.asked == {"host": 2, "advisor": 2}
    assert advisor.observed == [True, False, False, True]          # its governor sees only its own
    assert choir.agrees(object()) and "beside it" in choir.describe()


def test_attach_takes_both_where_the_plan_places_them_and_the_morning_lets_the_host_go(monkeypatch):
    from brain import teacher as teacher_module

    loaded = {}

    def load(spec):
        made = Teacher(Core(spec.name))
        loaded[spec.name] = (spec, made.core)
        return made
    monkeypatch.setattr(teacher_module.LanguageTeacher, "load", staticmethod(load))
    monkeypatch.setenv(nt.HOST_ENV, "remote:auto:Qwen/Qwen3.5-2B")
    monkeypatch.setenv(nt.ADDRESS_ENV, "llama:http://night-teacher:8091#/m.gguf")
    trainer = SimpleNamespace(teacher=None, tokenizer=object(), cfg=SimpleNamespace(distillation_temperature=2.0))
    tonight = nt.attach(trainer, log=lambda line: None)
    assert isinstance(trainer.teacher.core, nt.Choir) and tonight.governor is not None
    spec, host_core = loaded["remote:auto:Qwen/Qwen3.5-2B"]
    assert spec.quantize == "4bit" and spec.device == "cuda"
    assert loaded["llama:http://night-teacher:8091#/m.gguf"][1].governor is tonight.governor
    # The morning: the choir's host lets its model go.
    assert tonight.release() == ["remote:auto:Qwen/Qwen3.5-2B"] and host_core.released == 1
    assert tonight.report()["host"] == "remote:auto:Qwen/Qwen3.5-2B"
    # A night with a teacher of its own that answers keeps it.
    trainer.teacher = SimpleNamespace(ready=True, core=SimpleNamespace(_capable=lambda kind: ["gpu-pc"]))
    assert nt.attach(trainer, log=lambda line: None) is None
