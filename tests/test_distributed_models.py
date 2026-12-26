"""The teacher and the instruments on another machine, end to end on 127.0.0.1.

A coordinator and workers in this process, scratch cores with local BPE tokenizers (no
download): remote targets equal local ones, a sub-vocabulary brain distils through a
remote teacher, a vocabulary mismatch is refused, the next batch's targets are computed
while the current one trains, a vanished device costs steps and not the run, a remote
voice speaks through build_mind, and a worker whose owner allowed no model declines.
"""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_distributed_cluster import _Stub, make_cluster, wait_for  # noqa: E402
from test_interfaces_mind import make_session, tiny  # noqa: E402,F401

import brain.remote as remote  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.core.tokenizer import BPETokenizer  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import TextCorpusDataset  # noqa: E402
from brain.data.subvocab import (  # noqa: E402
    SubVocabulary, always_kept, clear_registry, fingerprint, select_kept,
)
from brain.data.tokenizer import _CACHE, tokenizer_for  # noqa: E402
from brain.distributed import models, tasks  # noqa: E402
from brain.distributed.coordinator import RemoteTaskError  # noqa: E402
from brain.distributed.limits import Limits  # noqa: E402
from brain.distributed.worker import Worker  # noqa: E402
from brain.remote import RemoteTeacherCore  # noqa: E402
from brain.teacher import LanguageTeacher, TeacherSpec, build_named_core  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

pytestmark = pytest.mark.skipif(not getattr(__import__("ssl"), "HAS_PSK", False),
                                reason="TLS-PSK needs Python 3.13+")

PROSE = ("the quick brown fox jumps over the lazy dog while the cat watches "
         "from the warm windowsill and the kettle starts to sing. ") * 200


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("remote-teacher")
    text = root / "text"
    text.mkdir()
    (text / "book.txt").write_text(PROSE)
    other = root / "other.txt"
    other.write_text("".join(chr(0x3041 + i % 80) for i in range(20000)))

    full = root / "teacher.json"
    teacher_tok = BPETokenizer.train([text / "book.txt"], vocab_size=300, save_to=full)
    counts = np.zeros(teacher_tok.vocab_size, dtype=np.int64)
    np.add.at(counts, teacher_tok.encode(PROSE[:2000]), 1)
    always = always_kept(teacher_tok)
    kept = select_kept(counts, 1, always["bytes"] + always["special"])
    cut = SubVocabulary(f"bpe:{full}", teacher_tok.vocab_size, kept, counts[kept],
                        fingerprint(teacher_tok, kept)).save(root / "vocabulary.json")
    stranger = root / "stranger.json"
    BPETokenizer.train([other], vocab_size=300, save_to=stranger)
    yield {"root": root, "text": text, "full": full, "cut": cut, "stranger": stranger,
           "model": f"scratch:tiny:11:{full}", "kept": len(kept),
           "teacher_vocab": teacher_tok.vocab_size}
    clear_registry()
    _CACHE.clear()


@pytest.fixture
def cluster(tmp_path):
    made = make_cluster(tmp_path)
    previous = remote.use(made.coordinator)
    yield made
    remote.use(previous)
    for worker in made.workers:
        worker.stop(timeout=2)
    made.coordinator.stop()


def host(cluster, name, model, **kw):
    kw.setdefault("limits", Limits(max_cpu=1.0, models=[model]))
    return cluster.add(name, **kw)


def config(spec: str, teacher: str = "") -> Config:
    return dataclasses.replace(
        Config(), tokenizer=spec, teacher=teacher, model_dim=64, transformer_heads=4,
        memory_dim=96, transformer_layers=1, frame_encoder_layers=1,
        temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=1,
        language_production_layers=1, narrative_layers=1, video_frames=2,
        num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
        workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", sequence_length=2,
        negative_queue_size=64, warmup_steps=1, lifetime_experience_hours=1.0,
    )


def trainer_for(cfg) -> LifespanTrainer:
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                           curriculum=Curriculum(cfg))


def text_batch(cfg, root):
    return next(iter(DataLoader(TextCorpusDataset(root, cfg, sequence_length=2),
                                batch_size=2)))


def assert_same_targets(local, far):
    assert torch.equal(far["indices"], local["indices"].to(far["indices"].dtype))
    p, q = local["probabilities"].float(), far["probabilities"].float()
    # float16 on the wire: 11 significant bits, so a relative error of at most 2^-11,
    # plus subnormal spacing for the smallest probabilities.
    assert ((q - p).abs() <= p.abs() * 2.0 ** -10 + 1e-7).all()
    assert far["temperature"] == local["temperature"]


# ------------------------------------------------------------------ equality
def test_remote_targets_equal_local_targets(cluster, world, capsys):
    _CACHE.clear()
    clear_registry()
    worker = host(cluster, "pc-32gb", world["model"])
    local = LanguageTeacher.load(TeacherSpec(name=world["model"], temperature=2.0))
    far = LanguageTeacher.load(TeacherSpec(name=f"remote:pc-32gb:{world['model']}",
                                           temperature=2.0))
    assert far.ready and far.remote and not local.remote
    assert far.resident_gb == 0.0                    # nothing of it lives here
    assert far.vocab_size() == local.vocab_size() == world["teacher_vocab"]
    assert far.agrees_with(tokenizer_for(config(f"bpe:{world['full']}")))

    tokens = torch.randint(0, world["teacher_vocab"], (3, 21))
    for k in (8, 64):
        assert_same_targets(local.targets(tokens, k=k), far.targets(tokens, k=k))
    # A request ahead of time, collected later, is the same thing.
    future = far.request_targets(tokens, k=8)
    assert_same_targets(local.targets(tokens, k=8), far.collect(future))

    # Loaded once on the worker, kept for every later task.
    assert worker.models.loads == 1
    assert "pc-32gb" in far.describe() and "fp32" in far.describe()
    assert far.core.served == 3 and far.core.outage is None
    with pytest.raises(RuntimeError, match="top-k"):
        far.logits(tokens)


def test_a_subvocabulary_brain_distils_through_a_remote_teacher(cluster, world):
    _CACHE.clear()
    clear_registry()
    host(cluster, "pc-32gb", world["model"])
    cfg = config(f"sub:{world['cut']}", teacher=f"remote:pc-32gb:{world['model']}")
    trainer = trainer_for(cfg)
    assert trainer.teacher.remote
    assert trainer.teacher.vocab_size() == world["kept"] < world["teacher_vocab"]
    assert trainer.teacher.agrees_with(trainer.tokenizer)

    metrics = trainer.step("text", text_batch(cfg, world["text"]))
    assert metrics["distillation"] > 0.0
    assert 0.0 <= metrics["teacher_dropped_mass"] < 0.5
    assert metrics["teacher_missing"] == 0.0

    # The same targets a local teacher computes under the same cut.
    local = LanguageTeacher.load(TeacherSpec(name=world["model"], temperature=2.0))
    assert local.agrees_with(trainer.tokenizer)
    tokens = torch.randint(0, world["kept"], (2, 19))
    here = local.targets(tokens, k=16)
    there = trainer.teacher.targets(tokens, k=16)
    assert_same_targets(here, there)
    assert there["dropped_mass"] == pytest.approx(here["dropped_mass"], rel=1e-5)


# ------------------------------------------------------------------ identity
def test_a_mismatched_vocabulary_is_refused(cluster, world, capsys):
    _CACHE.clear()
    clear_registry()
    worker = host(cluster, "pc-32gb", world["model"])

    # By the worker, for any caller: a fingerprint that is not the one it loaded.
    params, body = models.pack_targets_request(
        torch.zeros(1, 4, dtype=torch.long), model=world["model"], fingerprint="0" * 64,
        k=4, temperature=2.0)
    future = cluster.coordinator.submit("teacher_targets", params, body)
    with pytest.raises(RemoteTaskError, match="vocabulary mismatch") as caught:
        future.result(timeout=20)
    assert len(caught.value.errors) == 1          # permanent: not retried elsewhere

    # Through a remote teacher whose vocabulary is another tokenizer of the same size.
    stranger = BPETokenizer.load(world["stranger"])
    assert stranger.vocab_size == world["teacher_vocab"]
    teacher = LanguageTeacher(TeacherSpec(name=f"remote:pc-32gb:{world['model']}"))
    teacher.core = RemoteTeacherCore("pc-32gb", world["model"], tokenizer=stranger)
    teacher.tokenizer = stranger
    assert teacher.agrees_with(stranger)          # its own tokenizer, before asking
    assert teacher.targets(torch.zeros(1, 4, dtype=torch.long), k=4) is None
    assert teacher.core.mismatch and "vocabulary mismatch" in teacher.core.mismatch
    teacher._verdicts.clear()
    assert not teacher.agrees_with(stranger)      # distillation stays off
    assert teacher.targets(torch.zeros(1, 4, dtype=torch.long), k=4) is None
    assert capsys.readouterr().out.count("refused") == 1
    assert worker.completed == 0


def test_task_parameters_are_checked_before_anything_loads(world, tmp_path):
    loads = []

    def loader(name, quantize, device):
        loads.append(name)
        raise AssertionError("nothing should load")

    host_ = models.ModelHost(loader=loader)
    limits = Limits(models=[world["model"]])
    good = {"model": world["model"], "tokenizer": "a" * 64, "rows": 1, "length": 2}

    def run(params, body=b"\x00" * 8):
        def inner():
            tasks.MODELS.set(host_)
            return tasks.run("teacher_targets", params, body, tmp_path, limits)
        return contextvars.copy_context().run(inner)

    for bad, message in (
        ({**good, "command": "id"}, "unknown parameter"),
        ({**good, "k": 0}, "k must be"),
        ({**good, "temperature": "hot"}, "temperature must be"),
        ({**good, "tokenizer": "nope"}, "expected form"),
        ({k: v for k, v in good.items() if k != "model"}, "model is required"),
        ({k: v for k, v in good.items() if k != "tokenizer"}, "tokenizer"),
        ({**good, "model": "Qwen/other"}, "has not allowed hosting"),
        ({**good, "quantize": "2bit"}, "quantize must be"),
        ({**good, "device": "tpu"}, "device must be"),
        ({**good, "length": 3}, "body is"),
        ({**good, "subvocab_bytes": 4}, "body is"),
    ):
        with pytest.raises(tasks.TaskError, match=message):
            run(bad)
    raw = b'{"kept":[1]}'
    with pytest.raises(tasks.TaskError, match="sha256"):
        run({**good, "subvocab_bytes": len(raw), "subvocab_sha256": "0" * 64}, raw + b"\0" * 8)
    with pytest.raises(tasks.TaskError, match="come together"):
        run({**good, "subvocab_bytes": len(raw)}, raw + b"\0" * 8)
    assert loads == []


# ------------------------------------------------------------------ prefetch
def test_the_next_batch_is_taught_while_this_one_trains(cluster, world):
    """Wall-clock of N steps is about max(step, teacher) per step with lookahead, and
    their sum without it. A worker that takes ``TEACHER`` s per request and a step that
    takes ``STEP`` s (sleeps: they do not depend on how loaded this machine is)."""
    _CACHE.clear()
    clear_registry()
    TEACHER, STEP, N = 0.4, 0.6, 5
    real = tasks.KINDS["teacher_targets"]

    def slow(params, body, workdir, limits):
        time.sleep(TEACHER)
        return real.handler(params, body, workdir, limits)

    kinds = dict(tasks.KINDS, teacher_targets=dataclasses.replace(real, handler=slow))
    host(cluster, "pc-32gb", world["model"], kinds=kinds)
    cfg = config(f"bpe:{world['full']}", teacher=f"remote:pc-32gb:{world['model']}")
    trainer = trainer_for(cfg)
    optimize = trainer._optimize

    def slow_optimize(loss):
        time.sleep(STEP)
        return optimize(loss)

    trainer._optimize = slow_optimize
    batch = text_batch(cfg, world["text"])
    trainer.step("text", dict(batch))                 # warm: the model loads remotely

    def run(batches):
        started = time.monotonic()
        reports = [trainer.step(source, item) for source, item in batches]
        return time.monotonic() - started, reports

    serial, plain = run([("text", dict(batch)) for _ in range(N)])
    overlapped, ahead = run(trainer.lookahead([("text", dict(batch)) for _ in range(N)]))

    assert all(r["distillation"] > 0.0 and r["teacher_missing"] == 0.0
               for r in plain + ahead)
    # Serially every step waits a whole teacher pass; ahead, only the first does.
    assert sum(r["teacher_wait"] for r in plain) >= 0.8 * N * TEACHER
    assert sum(r["teacher_wait"] for r in ahead[1:]) < 0.5 * (N - 1) * TEACHER
    # ~ N (TEACHER + STEP) = 5 s against ~ TEACHER + N STEP = 3.4 s: all but the first
    # teacher pass is hidden. Compared as time saved, so whatever the real compute of a
    # step costs on a loaded machine appears on both sides and cancels.
    assert serial >= N * (TEACHER + STEP) * 0.95
    assert serial - overlapped > 0.6 * (N - 1) * TEACHER, (serial, overlapped)


def test_a_local_teacher_is_not_drawn_ahead(world):
    _CACHE.clear()
    clear_registry()
    cfg = config(f"bpe:{world['full']}")
    trainer = trainer_for(cfg)
    trainer.teacher = LanguageTeacher.load(TeacherSpec(name=world["model"]))
    drawn = []

    def batches():
        for index in range(3):
            drawn.append(index)
            yield "text", {"index": index}

    seen = []
    for _source, item in trainer.lookahead(batches()):
        seen.append(item["index"])
        assert drawn[-1] == item["index"]             # nothing drawn early
        assert "teacher_targets" not in item
    assert seen == [0, 1, 2]
    # And a request is still a future, finished at once.
    tokens = torch.randint(0, world["teacher_vocab"], (1, 9))
    future = trainer.teacher.request_targets(tokens, k=4)
    assert future.done() and future.result()["indices"].shape == (1, 9, 4)


# ------------------------------------------------------------------- failure
def test_a_vanished_device_costs_steps_not_the_run(cluster, world, capsys):
    _CACHE.clear()
    clear_registry()
    first = host(cluster, "pc-32gb", world["model"])
    cfg = config(f"bpe:{world['full']}", teacher=f"remote:pc-32gb:{world['model']}")
    trainer = trainer_for(cfg)
    trainer.teacher.core.grace = 0.5
    batch = text_batch(cfg, world["text"])

    def steps(count):
        out = []
        for source, item in trainer.lookahead([("text", dict(batch)) for _ in range(count)]):
            started = time.monotonic()
            report = trainer.step(source, item)
            report["seconds"] = time.monotonic() - started
            out.append(report)
        return out

    assert all(r["distillation"] > 0.0 for r in steps(2))
    capsys.readouterr()

    first.crash()                                     # the card's machine goes away
    assert wait_for(lambda: first.device.id not in cluster.coordinator.sessions)
    lost = steps(4)
    assert all(r["distillation"] == 0.0 and r["teacher_missing"] == 1.0 for r in lost)
    assert all(r["seconds"] < 10.0 for r in lost)     # never stalls the run
    assert all(np.isfinite(r["language_model"]) for r in lost)
    said = capsys.readouterr().out
    assert said.count("Training continues on the corpus alone") == 1

    # The same device comes back (its owner restarts the worker): distillation resumes.
    back = Worker(first.join, coordinator=cluster.coordinator.address,
                  workdir=first.workdir, heartbeat=0.3, gpu_probe=False,
                  power=lambda: {"present": False}, power_interval=0, backoff=(0.1, 0.5),
                  limits=Limits(max_cpu=1.0, models=[world["model"]])).start()
    cluster.workers.append(back)
    assert wait_for(lambda: first.device.id in cluster.coordinator.sessions)
    resumed = steps(3)
    assert resumed[-1]["distillation"] > 0.0
    said = capsys.readouterr().out
    assert said.count("distillation resumes") == 1
    assert trainer.teacher.core.outage is None


def test_auto_finds_whichever_device_hosts_the_model(cluster, world):
    _CACHE.clear()
    clear_registry()
    cluster.add("phone")                              # hosts nothing
    host(cluster, "desk-pc", world["model"])
    teacher = LanguageTeacher.load(TeacherSpec(name=f"remote:auto:{world['model']}"))
    out = teacher.targets(torch.randint(0, world["teacher_vocab"], (1, 6)), k=4)
    assert out is not None and teacher.core.served_by == "desk-pc"


# ---------------------------------------------------------------- instruments
def test_a_remote_voice_speaks_through_build_mind(cluster, world, tiny, tmp_path):
    from brain.agency.build import build_mind, load_instrument

    worker = host(cluster, "pc-32gb", world["model"])
    spec = f"remote:pc-32gb:{world['model']}"
    mind = build_mind(make_session(tiny), checkpoint=tmp_path / "brain.pt", voice=spec,
                      consult=[spec], workspace=tmp_path / "workspace", journal=None,
                      loader=load_instrument)
    voice = mind.instruments.voice
    assert voice is not None and voice.remote and mind.instruments.consultants[spec]

    # Greedy text from the remote model is exactly what the same model says here.
    local = build_named_core(world["model"], device="cpu")
    prompt = torch.tensor([voice.tokenizer.encode("the quick brown")])
    here = local.generate_text(input_ids=prompt, max_new_tokens=6, greedy=True)
    there = voice.generate_text(input_ids=prompt, max_new_tokens=6, greedy=True)
    assert there == here and isinstance(there[0], str)

    answer = mind.instruments.consult("what does the fox do?", who=spec, max_new_tokens=5)
    assert answer["who"] == spec and isinstance(answer["answer"], str)
    assert mind.instruments.log[-1]["purpose"] == "consult"
    assert worker.completed >= 2 and worker.models.loads == 1


def test_a_remote_instrument_with_no_host_is_quietly_empty(cluster, world, capsys):
    instrument = remote.remote_instrument(f"remote:nowhere:{world['model']}")
    assert instrument is not None and "no device hosting it" in capsys.readouterr().out
    started = time.monotonic()
    assert instrument.generate_text(input_ids=torch.tensor([[1, 2]])) == []
    assert time.monotonic() - started < 2.0
    assert remote.remote_instrument("remote:no-model") is None


# ---------------------------------------------------------------------- owner
def test_a_worker_whose_owner_allowed_no_models_declines(cluster, world, capsys):
    _CACHE.clear()
    clear_registry()
    plain = cluster.add("cpu-pc")                         # models: none
    other = host(cluster, "gpu-pc", "Qwen/Qwen3.5-9B")    # another model, no GPU
    sessions = cluster.coordinator.sessions
    assert "teacher_targets" not in sessions[plain.device.id].kinds
    assert "generate" not in sessions[plain.device.id].kinds
    assert "teacher_targets" in sessions[other.device.id].kinds

    params = {"model": world["model"], "tokenizer": "a" * 64, "rows": 1, "length": 1}
    for worker, reason in ((plain, "has not allowed hosting any model"),
                           (other, f"has not allowed hosting {world['model']!r}")):
        for kind in ("teacher_targets", "generate"):
            stub = _Stub()
            worker._accept_task(stub, {"id": f"t-{kind}", "kind": kind, "params": params},
                                b"\0" * 4)
            assert stub.sent[0][2]["declined"] and reason in stub.sent[0][2]["error"]
    stub = _Stub()                                       # a GPU its owner did not allow
    other._accept_task(stub, {"id": "t-gpu", "kind": "generate", "params": {
        **params, "model": "Qwen/Qwen3.5-9B", "device": "gpu"}}, b"\0" * 4)
    assert "not allowed GPU work" in stub.sent[0][2]["error"]

    # Nobody may host it, so a remote teacher costs nothing and waits for nothing.
    assert cluster.coordinator.capable("teacher_targets", {"model": world["model"]}) == []
    teacher = LanguageTeacher.load(TeacherSpec(name=f"remote:auto:{world['model']}"))
    started = time.monotonic()
    for _ in range(3):
        assert teacher.targets(torch.zeros(1, 4, dtype=torch.long), k=4) is None
    assert time.monotonic() - started < 2.0
    assert capsys.readouterr().out.count("Training continues on the corpus alone") == 1
    assert plain.completed == other.completed == 0


def test_remote_names_are_parsed_and_checked():
    from brain.teacher import parse_scratch, split_remote
    from brain.teachers import TeacherChoice

    assert split_remote("remote:pc-32gb:Qwen/Qwen3.5-9B") == ("pc-32gb", "Qwen/Qwen3.5-9B")
    assert split_remote("remote:auto:scratch:tiny:1:/x.json") == (
        "auto", "scratch:tiny:1:/x.json")
    assert split_remote("Qwen/Qwen3.5-9B") is None
    for bad in ("remote:", "remote:pc", "remote::model", "remote:pc:"):
        with pytest.raises(ValueError):
            split_remote(bad)
    assert parse_scratch("scratch:tiny:3:bpe:/a/b.json") == ("tiny", 3, "/a/b.json")
    with pytest.raises(ValueError):
        parse_scratch("scratch:tiny:x")
    choice = TeacherChoice("remote:pc-32gb:Qwen/Qwen3.5-9B", "none", 0.0, "")
    assert choice.tokenizer() == "hf:Qwen/Qwen3.5-9B"
    assert hashlib.sha256(models.subvocab_payload(SubVocabulary("bpe:x", 10, [1, 2], None,
                                                                "f"))).hexdigest()


def test_hosting_needs_the_owner_and_the_software():
    caps = {"gpus": [], "hosting": True}
    assert "any model" in Limits().admits({"hosting": True}, caps)
    assert "cannot host" in Limits(models=["q"]).admits({"hosting": True},
                                                        {"hosting": False})
    assert Limits(models=["q"]).admits({"hosting": True, "model": "q"}, caps) is None
    assert "GPU" in Limits(models=["q"]).admits({"hosting": True, "model": "q",
                                                 "gpu": True}, caps)
    kind = tasks.KINDS["teacher_targets"]
    assert kind.needs_of({"model": "q", "device": "gpu"}) == {
        "hosting": True, "model": "q", "gpu": True}
    assert kind.needs_of("not a dict") == {"hosting": True}
    with pytest.raises(tasks.TaskError, match="not allowed GPU"):
        models.placement("gpu", Limits(models=["q"]))
    assert models.placement("auto", Limits(models=["q"])) == "cpu"


def test_a_model_is_loaded_once_and_the_oldest_let_go():
    import threading

    started = threading.Event()
    loads = []

    def loader(name, quantize, device):
        loads.append(name)
        started.set()
        time.sleep(0.2)
        return models.Hosted(name, quantize, device, core=None, tokenizer=None,
                             fingerprint="f" * 64, vocab_size=1)

    cache = models.ModelHost(capacity=2, loader=loader)
    got = []
    threads = [threading.Thread(target=lambda: got.append(cache.get("a", "none", "cpu")))
               for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert loads == ["a"] and len({id(h) for h in got}) == 1   # four asks, one load
    cache.get("b", "none", "cpu")
    cache.get("a", "none", "cpu")                              # a is now the newest
    cache.get("c", "none", "cpu")                              # so b goes
    assert cache.names() == ["a", "c"] and loads == ["a", "b", "c"]
    cache.get("a", "4bit", "cpu")                              # another quantization
    assert loads[-1] == "a" and cache.loads == 4


# ------------------------------------------------------ the teacher's device is kept
def _bulk_kinds(handler):
    """The worker's kinds with ``transcode`` replaced by ``handler`` (a stand-in for a
    long transcode that needs no ffmpeg)."""
    real = tasks.KINDS["transcode"]
    return dict(tasks.KINDS, transcode=dataclasses.replace(real, handler=handler, needs={}))


def _transcode(cluster):
    return cluster.coordinator.submit("transcode", {}, b"footage", needs={"ffmpeg": False})


@pytest.fixture
def reserving(tmp_path):
    made = []

    def build(model_reserve):
        cluster = make_cluster(tmp_path, model_reserve=model_reserve)
        made.append((cluster, remote.use(cluster.coordinator)))
        return cluster

    yield build
    for cluster, previous in made:
        remote.use(previous)
        for worker in cluster.workers:
            worker.stop(timeout=2)
        cluster.coordinator.stop()


def _ask(teacher, world):
    tokens = torch.randint(0, world["teacher_vocab"], (2, 12))
    started = time.monotonic()
    targets = teacher.wait(teacher.request(tokens, k=8, temperature=2.0))
    return targets, time.monotonic() - started


def test_a_long_transcode_does_not_delay_a_teacher_in_use(reserving, world):
    """A device that is serving targets is not given bulk work, so the next batch's
    targets never wait behind a transcode; a device with no model to host takes it."""
    _CACHE.clear()
    clear_registry()
    cluster = reserving(model_reserve=60.0)
    started = threading.Event()

    def long_transcode(params, body, workdir, limits):
        started.set()
        if tasks.CANCEL.get().wait(20):
            raise tasks.Cancelled("cancelled")
        return {"seconds": 20}, b"small"

    host(cluster, "pc-32gb", world["model"], kinds=_bulk_kinds(long_transcode))
    teacher = RemoteTeacherCore("pc-32gb", world["model"], coordinator=cluster.coordinator)
    assert _ask(teacher, world)[0] is not None          # the run is using it
    bulk = _transcode(cluster)
    time.sleep(0.6)
    assert not started.is_set()                         # not leased to the teacher's card
    row = next(r for r in cluster.coordinator.status() if r["name"] == "pc-32gb")
    assert row["reserved"].startswith("served a model task")
    assert cluster.coordinator.capacity("transcode", {}, {"ffmpeg": False}) == 0

    for _ in range(3):                                  # the next batches' targets
        targets, waited = _ask(teacher, world)
        assert targets is not None and waited < 3.0
    assert not started.is_set()

    cluster.add("cpu-pc", kinds=_bulk_kinds(lambda *a: ({"fast": True}, b"done")))
    result = bulk.result(timeout=10)
    assert result.device == "cpu-pc" and not started.is_set()


def test_an_idle_teacher_device_transcodes_and_gives_way(reserving, world):
    """Idle for longer than ``model_reserve``, the host takes bulk work; when targets
    are wanted again the transcode there is cancelled and queued again, the targets
    come at once, and the transcode finishes once the host is idle again."""
    _CACHE.clear()
    clear_registry()
    cluster = reserving(model_reserve=1.0)
    runs, started, stopped = [], threading.Event(), threading.Event()

    def long_transcode(params, body, workdir, limits):
        runs.append(time.monotonic())
        if len(runs) == 1:
            started.set()
            if tasks.CANCEL.get().wait(20):
                stopped.set()
                raise tasks.Cancelled("cancelled")
        return {"run": len(runs)}, b"small"

    worker = host(cluster, "pc-32gb", world["model"], kinds=_bulk_kinds(long_transcode))
    teacher = RemoteTeacherCore("pc-32gb", world["model"], coordinator=cluster.coordinator)
    assert _ask(teacher, world)[0] is not None          # loaded; then left idle
    time.sleep(1.2)
    bulk = _transcode(cluster)
    assert started.wait(5)                              # the idle host helps

    targets, waited = _ask(teacher, world)
    assert targets is not None and waited < 3.0         # not 20 s behind the transcode
    assert stopped.wait(5)
    result = bulk.result(timeout=15)                    # back on it once idle again
    assert result.device == "pc-32gb" and len(runs) == 2
    assert result.meta == {"run": 2}
    events = [event for _, event, *_ in cluster.coordinator.events]
    assert "preempt" in events
    stats = cluster.coordinator.stats[worker.device.id]
    assert stats["failed"] == 0 and stats["vanished"] == 0


def test_a_failed_load_leaves_nothing_behind_and_a_retry_loads():
    """A load that fails leaves no model cached and no loading gate behind for its key
    (one gate per failed model, kept for the worker's life), and the next ask loads."""
    attempts = []

    def loader(name, quantize, device):
        attempts.append(name)
        if len(attempts) == 1:
            raise tasks.TaskError("the download is not here yet")
        return models.Hosted(name, quantize, device, core=None, tokenizer=None,
                             fingerprint="f" * 64, vocab_size=1)

    cache = models.ModelHost(capacity=2, loader=loader)
    with pytest.raises(tasks.TaskError):
        cache.get("teacher", "none", "cpu")
    assert ("teacher", "none", "cpu") not in cache and cache._loading == {}
    assert cache.get("teacher", "none", "cpu").name == "teacher"
    assert cache.loads == 1 and cache._loading == {}


def test_a_load_that_fails_with_others_waiting_is_retried_once():
    """A load fails while a second task waits on it, and a third asks just then: the second
    retries the load and the third waits for it — one load, not two side by side (the gate
    of a failed load was dropped at once, so the third made its own and loaded too)."""
    first_fails, second_waits = threading.Event(), threading.Event()
    calls = []

    def loader(name, quantize, device):
        calls.append(threading.current_thread().name)
        if len(calls) == 1:
            first_fails.wait(5)
            raise tasks.TaskError("the first load failed")
        second_waits.wait(5)
        return models.Hosted(name, quantize, device, core=None, tokenizer=None,
                             fingerprint="f" * 64, vocab_size=1)

    cache = models.ModelHost(capacity=2, loader=loader)
    got, failed = [], []

    def ask():
        try:
            got.append(cache.get("teacher", "none", "cpu"))
        except tasks.TaskError:
            failed.append(True)

    first = threading.Thread(target=ask, name="first")
    second = threading.Thread(target=ask, name="second")
    first.start()
    assert wait_for(lambda: len(calls) == 1)
    second.start()
    time.sleep(0.2)                                  # the second waits on the first's load
    first_fails.set()
    assert wait_for(lambda: len(calls) == 2)         # the second loads now
    third = threading.Thread(target=ask, name="third")
    third.start()
    time.sleep(0.3)                                  # the third asks meanwhile
    second_waits.set()
    for thread in (first, second, third):
        thread.join(5)
    assert failed == [True] and len(got) == 2 and got[0] is got[1]
    assert calls == ["first", "second"] and cache.loads == 1 and cache._loading == {}
