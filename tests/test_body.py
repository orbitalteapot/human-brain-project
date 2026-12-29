"""The body schema: a device the owner adds becomes part of the self, and it knows at once
what that part can do.

Two halves. Without any network, a ``Body`` fed hand-written coordinator status rows:
what it renders is only what was measured, kinds come from capabilities and never from
names, the channels move when a part leaves, the Mind takes up and lets go of the
consultants its parts carry, the innate prior ranks a capable advisor first and gives
way to a few real answers, and a checkpoint from before the body channels loads and
perceives exactly as before. Then with real workers on 127.0.0.1 (TLS-PSK, Python
3.13+): a worker joining mid-conversation joins the body and its aux brain is asked
without a restart, leaving is felt and remembered, and a charging-only phone on
battery is a part it knows but cannot use.
"""

from __future__ import annotations

import ssl
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_aux_brains import LlamaCpp, cluster, llama, ollama, serve  # noqa: E402,F401
from test_distributed_cluster import wait_for  # noqa: E402
from test_interfaces_mind import make_session  # noqa: E402
from test_mind_round2 import favour, make_mind, tiny  # noqa: E402,F401

import brain.remote as remote  # noqa: E402
from brain import Brain  # noqa: E402
from brain.agency.mind import PRIOR_COUNT, PRIOR_GAIN, Advisors, Instruments  # noqa: E402
from brain.checkpoint import load_compatible  # noqa: E402
from brain.distributed.limits import Limits  # noqa: E402
from brain.regions.basal_ganglia import ACTIONS  # noqa: E402
from brain.selfhood import CHANNELS, Body, InteroceptiveEncoder, InteroceptiveState  # noqa: E402
from brain.selfhood.interoception import InteroceptiveMonitor, _grown_linear, widen  # noqa: E402

needs_psk = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False),
                               reason="TLS-PSK needs Python 3.13+")

GiB = 1 << 30
#: This machine, as the tests declare it (so nothing depends on the test host).
HERE = {"cpu_cores": 4, "memory": {"total": 16 * GiB}, "gpus": [],
        "battery": {"present": False, "charging": None, "percent": None}}
CONSULT = ACTIONS.index("consult")


def row(name, *, connected=True, available=True, reason=None, cores=8, memory=None,
        gpus=(), android=False, battery=None, aux=(), models=(), kinds=None,
        max_cpu=1.0, gpu=False, revoked=False):
    """One row of ``Coordinator.status()``."""
    capabilities = {"cpu_cores": cores, "gpus": [dict(g) for g in gpus], "android": android,
                    "battery": battery or {"present": False}}
    if memory is not None:
        capabilities["memory"] = {"total": memory}
    if aux:
        capabilities["aux"] = [dict(a) for a in aux]
    kinds = list(kinds if kinds is not None else
                 ["transcode", "vocab_count"] + (["complete"] if aux else [])
                 + (["generate", "teacher_targets"] if models else []))
    return {"name": name, "id": f"id-{name}", "revoked": revoked, "connected": connected,
            "available": available if connected else None, "reason": reason,
            "capabilities": capabilities if connected else None,
            "limits": {"max_cpu": max_cpu, "gpu": gpu, "models": list(models),
                       "aux": [a["name"] for a in aux]} if connected else None,
            "kinds": kinds if connected else [], "current": []}


def gpu_pc(**kw):
    return row("pc", cores=16, memory=64 * GiB, gpu=True,
               gpus=[{"name": "RTX 5090", "memory": 32 * GiB}],
               aux=[{"name": "big", "backend": "llamacpp", "model": "qwen-7b.gguf",
                     "healthy": True, "parameters": 7_600_000_000}], **kw)


def phone(**kw):
    kw.setdefault("battery", {"present": True, "charging": True, "percent": 80})
    return row("phone", cores=8, memory=8 * GiB, android=True,
               aux=[{"name": "tiny", "backend": "llamacpp", "model": "qwen-0.5b.gguf",
                     "healthy": True, "parameters": 500_000_000}], **kw)


class AuxBrain:
    """A text-native consultant, standing in for what ``load_instrument`` returns."""

    def __init__(self, name, answer="an answer"):
        self.name, self.answer, self.asked = name, answer, 0

    def complete(self, prompt, max_new_tokens=128, temperature=0.4, top_p=0.9):
        self.asked += 1
        return self.answer


# ------------------------------------------------------------------ the schema
def test_kinds_come_from_measurements_never_from_names():
    body = Body(local=HERE)
    body.update([row("gpu-monster", cores=2),                      # a name, no GPU
                 row("pc", android=True),                           # a phone, named pc
                 row("phone", gpus=[{"name": "RTX 4090", "memory": 24 * GiB}])])
    kinds = {p.name: p.kind for p in body.parts()}
    assert kinds == {"this machine": "this machine", "gpu-monster": "CPU PC",
                     "pc": "phone", "phone": "GPU PC"}


def test_describe_renders_only_measured_fields():
    body = Body(local={"cpu_cores": 4})                # nothing else measured here
    body.update([row("bare", cores=2, kinds=[])])       # no memory, no GPU, no battery
    text = body.describe()
    assert "This machine: 4 CPU cores. It runs the brain." in text
    assert not any(w in text.split() for w in ("I", "me", "my", "My"))   # data, not its words
    assert "bare, a CPU PC: 2 CPU cores. It is usable now." in text
    for unmeasured in ("GiB", "battery", "GPU", "offers", "parameters"):
        assert unmeasured not in text, unmeasured

    body.update([phone(battery={"present": True, "charging": False, "percent": 40},
                       available=False,
                       reason="charging-only, and the device is not charging")])
    text = body.describe()
    assert ("phone, a phone: 8 CPU cores, 8.0 GiB of memory, battery 40%, not charging. "
            "It offers the aux brain phone/tiny (llamacpp, qwen-0.5b.gguf, 500M "
            "parameters, answering), transcoding and vocabulary counting. "
            "It is unavailable: on battery.") in text
    assert body.part("phone").state == "unavailable: on battery"


def test_parts_join_leave_and_return_and_the_channels_follow():
    body = Body(local=HERE)
    assert body.channels() == {"parts_available": 1.0, "compute_available": 1.0}
    assert body.describe().startswith("Body: this machine alone.")
    events = body.update([gpu_pc(), phone()])
    assert [(e.part, e.kind) for e in events] == [("pc", "joined"), ("phone", "joined")]
    assert body.channels() == {"parts_available": 1.0, "compute_available": 1.0}

    events = body.update([gpu_pc(), phone(connected=False)])
    assert [(e.part, e.kind) for e in events] == [("phone", "left")]
    channels = body.channels()
    assert channels["parts_available"] == pytest.approx(2 / 3)
    # cores 4 + 16 known, 8 gone; GPU memory all still here
    assert channels["compute_available"] == pytest.approx((20 / 28 + 1.0) / 2)
    assert body.part("phone").state == "not connected"           # known, and missing

    events = body.update([gpu_pc(available=False, reason="outside active hours 22:00-07:00"),
                          phone()])
    assert [(e.part, e.kind) for e in events] == [("pc", "unavailable"), ("phone", "joined")]
    assert body.part("pc").state == "unavailable: outside its hours (22:00-07:00)"
    assert "rejoined" in events[1].text
    assert body.channels()["compute_available"] < 0.5           # the GPU is out of reach
    events = body.update([gpu_pc(), phone(revoked=True)])
    assert [(e.part, e.kind) for e in events] == [("pc", "returned"), ("phone", "removed")]
    assert body.part("phone") is None
    assert [e.seq for e in body.events_since(0)] == list(range(1, 8))
    assert [e.kind for e in body.events_since(5)] == ["returned", "removed"]


def test_what_a_part_offers_is_what_its_owner_allowed_and_its_worker_runs():
    pc = row("pc", cores=16, gpu=True, gpus=[{"name": "RTX 5090", "memory": 32 * GiB}],
             models=["Qwen/Qwen3.5-9B"],
             aux=[{"name": "ok", "backend": "ollama", "model": "m", "healthy": True}])
    # The worker lists one its owner did not declare: not offered, whatever it says.
    pc["capabilities"]["aux"].append({"name": "sneaky", "backend": "ollama"})
    body = Body(local=HERE)
    body.update([pc])
    assert [o.name for o in body.offered()] == ["remote:pc:Qwen/Qwen3.5-9B", "pc/ok"]
    model = body.offer("remote:pc:Qwen/Qwen3.5-9B")
    assert model.uses == ("teacher", "voice", "consultant")
    assert model.spec == "remote:pc:Qwen/Qwen3.5-9B" and body.offer("pc/ok").spec == \
        "remote:pc:aux:ok"
    assert {o.name for o in body.part("pc").offers if o.role == "work"} == {
        "transcoding", "vocabulary counting"}
    # A worker that cannot run the kinds offers nothing through them.
    body.update([dict(pc, kinds=["transcode"])])
    assert body.offered() == [] and [o.name for o in body.part("pc").offers] == [
        "transcoding"]


# ------------------------------------------------------------------- instinct
def test_a_capable_new_advisor_starts_ahead_of_an_untried_weak_one():
    body = Body(local=HERE)
    body.update([gpu_pc(), phone()])
    big, tiny_ = body.prior("pc/big"), body.prior("phone/tiny")
    assert big.score > tiny_.score
    assert "7.6B parameters" in big.basis and "a GPU with 32 GiB" in big.basis
    assert "500M parameters" in tiny_.basis and "a CPU with 8.0 GiB" in tiny_.basis

    advisors = Advisors()
    assert advisors.choose(["phone/tiny", "pc/big"], "general") == "phone/tiny"  # as before
    advisors.instinct("phone/tiny", tiny_.score, tiny_.basis)
    advisors.instinct("pc/big", big.score, big.basis)
    assert advisors.choose(["phone/tiny", "pc/big"], "general") == "pc/big"
    assert advisors.estimate("pc/big", "general") > advisors.estimate("phone/tiny", "general")
    # A prior is small: worth one answer of at most PRIOR_GAIN.
    assert advisors.estimate("pc/big", "general") == pytest.approx(PRIOR_GAIN * big.score)
    assert PRIOR_COUNT == 1.0 and PRIOR_GAIN <= 0.01


def test_a_few_answers_that_do_not_help_overturn_the_prior():
    body = Body(local=HERE)
    body.update([gpu_pc(), phone()])
    advisors = Advisors()
    for name in ("pc/big", "phone/tiny"):
        prior = body.prior(name)
        advisors.instinct(name, prior.score, prior.basis)
    names = ["pc/big", "phone/tiny"]
    # One answer each: the big one did nothing, the small one helped a little. The
    # prior still counts as much as that one answer, so the big one stays ahead...
    advisors.credit("pc/big", "general", 0.0)
    advisors.credit("phone/tiny", "general", 0.004)
    assert advisors.choose(names, "general", explore=False) == "pc/big"
    # ...and two more of the same are enough to overturn it.
    for _ in range(2):
        advisors.credit("pc/big", "general", 0.0)
        advisors.credit("phone/tiny", "general", 0.004)
    assert advisors.choose(names, "general", explore=False) == "phone/tiny"
    # Answers that lower its confidence overturn it faster still.
    other = Advisors()
    other.instinct("pc/big", 1.0)
    other.instinct("phone/tiny", 0.0)
    other.credit("phone/tiny", "general", 0.0)
    other.credit("pc/big", "general", -0.02)
    assert other.choose(names, "general", explore=False) == "phone/tiny"


def test_latency_once_measured_refines_the_prior():
    body = Body(local=HERE)
    body.update([phone()])
    before = body.prior("phone/tiny")
    assert body.prior("phone/tiny", latency=1.0).score > before.score
    assert body.prior("phone/tiny", latency=110.0).score < before.score
    assert "answered in 110.0 s" in body.prior("phone/tiny", latency=110.0).basis
    assert body.prior("nobody/here") is None


# ----------------------------------------------------------------- the Mind
def test_the_mind_takes_up_and_lets_go_of_what_its_parts_carry(tiny):
    body = Body(local=HERE)
    loaded = []

    def loader(spec):
        loaded.append(spec)
        return AuxBrain(spec)

    mind = make_mind(tiny, body=body.view(), instrument_loader=loader)
    assert mind.instruments.consultants == {} and not mind._feasible()[CONSULT]

    body.update([phone(), gpu_pc()])            # two devices connect mid-conversation
    mind.explore = False
    favour(mind, consult=6.0, attend=-6.0, ask=-6.0, use_tool=-6.0, replay=-6.0,
           report=-6.0)
    mind.turn("what is the capital of norway?")
    assert set(mind.instruments.consultants) == {"phone/tiny", "pc/big"}
    assert mind.carried == ["pc/big", "phone/tiny"]
    assert sorted(loaded) == ["remote:pc:aux:big", "remote:phone:aux:tiny"]
    consults = [d.instrument for d in mind.decisions if d.action == "consult"]
    assert consults[0] == "pc/big"            # the capable one first, by instinct
    assert set(mind.advisors.innate) == {"phone/tiny", "pc/big"}
    joined = [e.text for e in mind.self_model.recent(10, kind="body")]
    assert any(t.startswith("phone joined my body") for t in joined)
    assert mind.session.self_observation["state"].parts_available == 1.0

    body.update([gpu_pc()])                     # the phone is unenrolled: gone
    mind.turn("and now?")
    assert set(mind.instruments.consultants) == {"pc/big"}
    assert "phone/tiny" in mind.advisors.table    # what it learned is kept
    assert mind.self_model.recent(1, kind="body")[0].text == "phone was removed by its owner"


def test_a_consultant_the_owner_named_is_never_let_go(tiny):
    body = Body(local=HERE)
    body.update([phone()])
    named = AuxBrain("phone/tiny")
    mind = make_mind(tiny, instruments=Instruments(consultants={"phone/tiny": named}),
                     body=body.view(), instrument_loader=lambda spec: AuxBrain(spec))
    assert mind.instruments.consultants["phone/tiny"] is named and mind.carried == []
    assert "phone/tiny" in mind.advisors.innate        # but it knows what carries it
    body.update([phone(connected=False)])
    mind.embody()
    assert mind.instruments.consultants["phone/tiny"] is named
    assert mind.consultable() == [] and not mind._feasible()[CONSULT]


def test_losing_a_part_registers_in_the_self_and_how_it_says_it(tiny):
    body = Body(local=HERE)
    body.update([gpu_pc()])
    mind = make_mind(tiny, body=body.view(), instrument_loader=lambda spec: None)
    mind.turn("hello")
    whole = mind.session.self_observation["state"]
    assert (whole.parts_available, whole.compute_available) == (1.0, 1.0)
    assert "part of its body unavailable" not in whole.describe()

    body.update([gpu_pc(connected=False)])
    mind.turn("hello again")
    state = mind.session.self_observation["state"]
    assert state.parts_available == pytest.approx(0.5)
    assert state.compute_available < 1.0
    assert "part of its body unavailable (parts 0.50" in state.describe()
    # The next moment perceives it: the carried state is what the workspace reads.
    carried = InteroceptiveState.from_tensor(mind.session.state.interoception)
    assert carried.parts_available == pytest.approx(0.5)
    how = mind.how_are_you()
    assert "Body: 2 parts; 1 usable now." in how
    assert "pc, a GPU PC" in how and "It is not connected." in how
    assert any(e.text == "pc left: it is not connected"
               for e in mind.self_model.recent(5, kind="body"))


# ------------------------------------------------------------- interoception
OLD_CHANNELS = ("surprise", "surprise_trend", "learning_progress", "expected_progress",
                "progress_error", "confidence", "memory_margin", "familiarity", "valence",
                "arousal", "control", "curiosity_drive", "boredom_drive", "sleep_pressure",
                "time_since_boundary", "age_fraction")


def test_the_body_channels_are_appended_and_training_reads_them_whole():
    assert tuple(CHANNELS[:len(OLD_CHANNELS)]) == OLD_CHANNELS      # never reordered
    body = len(OLD_CHANNELS)
    assert tuple(CHANNELS[body:body + 2]) == ("parts_available", "compute_available")
    assert InteroceptiveEncoder.GROUPS["condition"][:2] == ("sleep_pressure", "age_fraction")
    monitor = InteroceptiveMonitor()
    state = monitor.observe(surprise=0.2)                # what training calls
    assert (state.parts_available, state.compute_available) == (1.0, 1.0)
    state = monitor.observe(embodiment={"parts_available": 0.5, "compute_available": 7})
    assert (state.parts_available, state.compute_available) == (0.5, 1.0)   # clamped
    old = torch.rand(3, len(OLD_CHANNELS))
    wide = widen(old)
    assert wide.shape == (3, len(CHANNELS)) and torch.equal(wide[:, :16], old)
    assert torch.equal(wide[:, 16:18], torch.ones(3, 2))
    assert widen(wide) is wide
    with pytest.raises(ValueError, match="newer"):
        widen(torch.zeros(1, len(CHANNELS) + 1))


def test_a_new_layer_starts_as_the_old_one_did_plus_zero_columns():
    torch.manual_seed(3)
    old = torch.nn.Linear(2, 8)
    torch.manual_seed(3)
    grown = _grown_linear(4, 2, 8)
    assert grown.in_features == 4 and grown.weight.shape == (8, 4)
    assert torch.equal(grown.weight[:, :2], old.weight) and torch.equal(grown.bias, old.bias)
    assert torch.count_nonzero(grown.weight[:, 2:]) == 0
    torch.manual_seed(3)
    torch.nn.Linear(2, 8)
    after_old = torch.rand(4)
    torch.manual_seed(3)
    _grown_linear(4, 2, 8)
    assert torch.equal(torch.rand(4), after_old)            # the same draws, no more


def test_a_checkpoint_from_before_the_body_channels_loads_and_perceives_as_before(
        tiny, monkeypatch):
    key = "insula.encoder.projections.condition.0.weight"
    with monkeypatch.context() as patch:          # the encoder as it was
        patch.setattr(InteroceptiveEncoder, "GROUPS",
                      {**InteroceptiveEncoder.GROUPS,
                       "condition": ("sleep_pressure", "age_fraction")})
        patch.setattr(InteroceptiveEncoder, "APPENDED", {})
        torch.manual_seed(0)
        old = Brain(tiny).eval()
    saved = old.state_dict()
    assert saved[key].shape[1] == 2

    torch.manual_seed(0)
    new = Brain(tiny).eval()
    for name, tensor in new.state_dict().items():   # adding the channels moved nothing
        if name == key:
            assert torch.equal(tensor[:, :2], saved[key])
            assert torch.count_nonzero(tensor[:, 2:]) == 0
        else:
            assert torch.equal(tensor, saved[name]), name

    torch.manual_seed(1)
    migrated = Brain(tiny).eval()
    loaded, skipped, missing = load_compatible(migrated, saved)
    assert not skipped and not missing and loaded == len(saved)
    for whole in (1.0, 0.25):
        state = InteroceptiveState(confidence=0.8, surprise=0.3, sleep_pressure=0.6,
                                   age_fraction=0.1, parts_available=whole,
                                   compute_available=whole).to_tensor(2)
        with torch.no_grad():
            assert torch.allclose(old.self_system.tokens(state),
                                  migrated.self_system.tokens(state))


def test_a_state_saved_before_the_body_channels_still_perceives(tiny):
    session = make_session(tiny)
    session.state.interoception = torch.rand(1, len(OLD_CHANNELS))   # a MindState of then
    session.perceive("hello")
    assert session.state.interoception.shape == (1, len(CHANNELS))


# ------------------------------------------------------------ real devices
def _mind(tiny, tmp_path, body, **kw):
    from brain.agency.build import build_mind, load_instrument

    return build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt",
                      workspace=tmp_path / "workspace", journal=None,
                      loader=load_instrument, body=body, **kw)


@needs_psk
def test_a_device_joining_mid_conversation_joins_the_body_and_is_asked(
        cluster, llama, tiny, tmp_path):
    nerves = remote.Nerves(Body(local=HERE), coordinator=cluster.coordinator,
                           interval=0.05).start()
    try:
        mind = _mind(tiny, tmp_path, nerves.body)
        assert mind.instruments.consultants == {}
        assert [p.name for p in mind.body.parts()] == ["this machine"]
        mind.turn("hello")

        worker = cluster.add("phone", aux=[f"tiny=llamacpp:http://127.0.0.1:{llama.server_port}"])
        assert wait_for(lambda: mind.body.part("phone") is not None, timeout=5)
        mind.explore = False
        favour(mind, consult=6.0, attend=-6.0, ask=-6.0, use_tool=-6.0, replay=-6.0,
               report=-6.0)
        mind.turn("what is the capital of norway?")       # no restart, no --aux
        assert mind.carried == ["phone/tiny"]
        assert isinstance(mind.instruments.consultants["phone/tiny"], remote.RemoteAuxBrain)
        assert [d.instrument for d in mind.decisions if d.action == "consult"][0] == \
            "phone/tiny"
        assert any(path == "/completion" for _, path, _ in llama.seen)
        assert mind.session.self_observation["state"].parts_available == 1.0

        worker.crash()                                    # the phone is switched off
        assert wait_for(lambda: not mind.body.part("phone").connected, timeout=5)
        mind.turn("are you still there?")
        assert "phone/tiny" not in mind.instruments.consultants and mind.carried == []
        assert "phone/tiny" in mind.advisors.table        # what asking taught it stays
        texts = [e.text for e in mind.self_model.recent(10, kind="body")]
        assert any(t.startswith("phone joined my body") for t in texts)
        assert "phone left: it is not connected" in texts
        assert mind.session.self_observation["state"].parts_available == pytest.approx(0.5)
        assert mind.session.self_observation["state"].compute_available < 1.0
    finally:
        nerves.stop()


@needs_psk
def test_a_charging_only_phone_on_battery_is_known_but_not_usable(
        cluster, llama, tiny, tmp_path, monkeypatch):
    from brain.distributed import capabilities

    body = Body(local=HERE)
    monkeypatch.setattr(capabilities, "is_android", lambda: True)   # as Termux reports
    power = {"present": True, "charging": False, "percent": 40}
    cluster.add("phone", power=lambda: dict(power), power_interval=0,
                limits=Limits(max_cpu=1.0, charging_only=True),
                aux=[f"tiny=llamacpp:http://127.0.0.1:{llama.server_port}"])
    nerves = remote.Nerves(body, coordinator=cluster.coordinator, interval=0.05)
    nerves.refresh()
    part = body.part("phone")
    assert part.kind == "phone" and part.state == "unavailable: on battery"
    text = body.describe()
    assert "phone, a phone:" in text and "battery 40%, not charging" in text
    assert "It is unavailable: on battery." in text

    mind = _mind(tiny, tmp_path, body)
    assert "phone/tiny" in mind.instruments.consultants      # it knows it has it...
    assert mind.consultable() == [] and not mind._feasible()[CONSULT]   # ...not now

    power["charging"] = True                                  # plugged in
    assert wait_for(lambda: (nerves.refresh(), body.part("phone").usable)[1], timeout=5)
    assert body.recent_events(1)[0].kind == "returned"
    assert mind.consultable() == ["phone/tiny"]
    mind.embody()
    kinds = [e.text for e in mind.self_model.recent(5, kind="body")]
    assert "phone is unavailable: on battery" in kinds and "phone is available again" in kinds


class LlamaCppSized(LlamaCpp):
    """llama.cpp's server reporting its model's size at /v1/models."""

    def do_GET(self):
        if self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{
                "id": "qwen", "object": "model",
                "meta": {"n_params": 7_615_616_512, "size": 4_683_073_536}}]})
        else:
            super().do_GET()


@needs_psk
def test_the_size_a_server_reports_reaches_the_prior(cluster, ollama, tiny, tmp_path):
    sized = serve(LlamaCppSized, "an answer")
    try:
        cluster.add("pc", aux=[f"big=llamacpp:http://127.0.0.1:{sized.server_port}",
                               f"small=ollama:qwen2.5:1.5b@http://127.0.0.1:{ollama.server_port}"])
        found = {a["name"]: a for a in cluster.coordinator.aux_brains()}
        assert found["big"]["parameters"] == 7_615_616_512
        assert found["small"]["parameters"] == 1_500_000_000
        body = Body(local=HERE)
        remote.Nerves(body, coordinator=cluster.coordinator).refresh()
        assert "7.6B parameters, as its server reports" in body.prior("pc/big").basis
        assert body.prior("pc/big").score > body.prior("pc/small").score
        mind = _mind(tiny, tmp_path, body)
        assert mind.advisors.choose(mind.consultable(), "general") == "pc/big"
    finally:
        sized.shutdown()
        sized.server_close()


def test_entry_points_give_the_self_its_body():
    root = Path(__file__).resolve().parent.parent
    for script in ("talk.py", "chat.py", "live.py"):
        source = (root / script).read_text(encoding="utf-8")
        assert "nerves = embody()" in source and "body=nerves.body" in source, script
        assert "nerves.stop()" in source, script
    talk = (root / "talk.py").read_text(encoding="utf-8")
    assert 'command == "body"' in talk and "/body" in talk


def test_embody_without_enrolled_devices_is_this_machine_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    previous = remote.use(None)
    try:
        nerves = remote.embody(log=lambda message: None)
        assert not nerves.fed
        assert [p.name for p in nerves.body.parts()] == ["this machine"]
        assert nerves.body.part("this machine").cores
        nerves.stop()
    finally:
        remote.use(previous)
