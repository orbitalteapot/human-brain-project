"""Senses trained in a second process on 127.0.0.1, over the device layer's TLS-PSK.

A region host is started the way its owner starts it (``python -m brain.regionparallel
host --join CODE``) with its own copy of the corpus; the coordinator trains the core.
These tests hold that the step it computes is the in-process one (itself held to the
single-machine step by ``test_region_parallel.py``), that frames never cross, that a
checkpoint assembles into one ``brain.pt`` that loads on one machine and resumes split,
and that a host that vanishes pauses training — or, with ``--fallback-local``, moves
its sense back — and never lets a step run without it.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.config import Config
from brain.curriculum import Curriculum
from brain.data import MediaWindowDataset, SpeechCorpusDataset
from brain.distributed import transport
from brain.distributed.devices import Registry
from brain.regionparallel.handles import PROTOCOL
from brain.regionparallel.host import RegionHost
from brain.regionparallel.regionset import RegionSet
from brain.regionparallel.runner import RegionError
from brain.regionparallel.server import RegionServer
from brain.training import LifespanTrainer

pytestmark = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False),
                                reason="TLS-PSK needs Python 3.13+")

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = 3


def tiny(**changes) -> Config:
    """Small, and without random draws — no dropout, no masks, no introspection
    perturbations — so a step on another process can be compared with one here value
    for value (the in-process tests cover the random draws)."""
    cfg = dataclasses.replace(
        Config(),
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3, image_size=32,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=WINDOWS,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
        dropout=0.0, visual_mask_ratio=0.0, audio_mask_ratio=0.0, introspection_rate=0.0,
        # Adam's moments in fp32 on every side, wherever bitsandbytes is installed too: the
        # tests compare them (through them, the gradients) to within float noise, and noise
        # that small can flip an 8-bit code by a whole step.
        use_8bit_optimizer=False,
    )
    return dataclasses.replace(cfg, **changes)


def brain(cfg: Config) -> Brain:
    torch.manual_seed(0)
    model = Brain(cfg)
    generator = torch.Generator().manual_seed(7)
    for module in (model.visual_cortex.top_down, model.auditory_cortex.top_down):
        last = module.project[-1]
        last.weight.data = torch.randn(last.weight.shape, generator=generator) * 0.05
    model.visual_cortex.slot_attention.slot_log_sigma.data.fill_(-30.0)
    return model


def wait_for(predicate, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return bool(predicate())


class Cluster:
    """A coordinator's region port on 127.0.0.1 and region hosts in other processes."""

    def __init__(self, folder: Path, video: Path, speech: Path):
        self.folder = folder
        self.video = video
        self.speech = speech
        self.registry = Registry(folder / "devices.json")
        self.server = RegionServer(self.registry, host="127.0.0.1", port=0,
                                   silence=5.0, log=lambda _: None).start()
        # The host's own copy of the corpus: the same files, somewhere else.
        self.media_copy = folder / "host-media"
        self.media_copy.mkdir()
        for path in video.parent.iterdir():
            shutil.copy(path, self.media_copy / path.name)
        self.speech_copy = folder / "host-speech"
        shutil.copytree(speech, self.speech_copy)
        self.codes = {}
        self.processes = []

    def pair(self, name: str) -> str:
        if name not in self.codes:
            device = self.registry.add(name)
            self.codes[name] = self.registry.join_code(device, f"127.0.0.1:{self.server.port}")
        return self.codes[name]

    def spawn(self, name: str, media: Path = None) -> subprocess.Popen:
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONPATH=str(ROOT))
        process = subprocess.Popen(
            [sys.executable, "-m", "brain.regionparallel", "host", "--join", self.pair(name),
             "--coordinator", f"127.0.0.1:{self.server.port}",
             "--media", str(media or self.media_copy), "--speech", str(self.speech_copy),
             "--device", "cpu", "--workdir", str(self.folder / f"work-{name}")],
            env=env, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.processes.append(process)
        return process

    def regions(self, cfg, placement, **options) -> RegionSet:
        options.setdefault("micro_batches", 2)
        options.setdefault("connect_timeout", 60.0)
        options.setdefault("answer_timeout", 60.0)
        return RegionSet(cfg, torch.device("cpu"), placement, server=self.server,
                         media_root=self.video, speech_root=self.speech, **options)

    def close(self) -> None:
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                process.wait(10)
        self.server.stop()


@pytest.fixture
def cluster(tmp_path, video_file, speech_dir):
    made = Cluster(tmp_path, video_file, speech_dir)
    yield made
    made.close()


def media_batches(cfg, video, rows=2):
    return iter(DataLoader(MediaWindowDataset(video, cfg, sequence_length=WINDOWS),
                           batch_size=rows))


def trainer_for(cfg, regions=None, steps=50):
    trainer = LifespanTrainer(brain(cfg), cfg, torch.device("cpu"), total_steps=steps,
                              curriculum=Curriculum(cfg), regions=regions)
    trainer.curriculum.gates = lambda: {"grounding": 0.5}
    return trainer


def detached_reference(cfg, split):
    """The single-machine trainer with the split senses' context detached."""
    trainer = trainer_for(cfg)

    def detach(module, args, kwargs):
        if kwargs.get("modulation") is not None:
            kwargs["modulation"] = kwargs["modulation"].detach()
        return args, kwargs

    for name in split:
        getattr(trainer.model, name).register_forward_pre_hook(detach, with_kwargs=True)
    return trainer


def whole_brain(trainer) -> dict:
    """Every weight of a trainer's brain, assembled, by its single-machine name."""
    model, _, _ = trainer._whole_state()
    return {k: v.detach().clone() for k, v in model.items()}


def assert_same_brain(a: dict, b: dict, rtol=0.0, atol=0.0):
    assert set(a) == set(b)
    for name in a:
        assert torch.allclose(a[name].float(), b[name].float(), rtol=rtol, atol=atol), name


def moments(trainer) -> dict:
    """Adam's first moment of every parameter, by name, from the whole brain's
    optimizer state as a checkpoint would hold it. After a step it is a fixed linear
    function of the gradients, so comparing it compares the gradients themselves —
    the ones on the host included, which never leave it otherwise."""
    from brain.optim import adam_moments
    from brain.regionparallel import assemble

    _, _, optimizer = trainer._whole_state()
    names = [n for group in assemble.layout(trainer.cfg) for n in group]
    found = {names[i]: adam_moments(entry) for i, entry in optimizer["state"].items()}
    return {name: kept[0] for name, kept in found.items() if kept is not None}


def assert_same_training(reference, apart):
    """The same gradients (through Adam's moments) and, to within what float noise in
    a near-zero gradient can flip in one Adam step, the same weights."""
    ours, theirs = moments(apart), moments(reference)
    assert set(ours) == set(theirs)
    scale = max(v.abs().max().item() for v in theirs.values())
    for name, value in theirs.items():
        assert bool(((value - ours[name]).abs()
                     <= 1e-4 * value.abs().max() + 1e-6 * scale).all()), name
    lr = reference.cfg.learning_rate
    assert_same_brain(whole_brain(reference), whole_brain(apart), atol=4 * lr)


# ---------------------------------------------------------------------- the step
def test_vision_on_another_process_computes_the_in_process_step(cluster):
    cfg = tiny()
    cluster.spawn("pc32")
    regions = cluster.regions(cfg, {"vision": "pc32"})
    apart = trainer_for(cfg, regions)
    reference = detached_reference(cfg, ["visual_cortex"])
    batches = media_batches(cfg, cluster.video)
    for _ in range(2):
        batch = next(batches)
        theirs = reference.step("media", batch)
        ours = apart.step("media", batch)
        assert ours["loss"] == pytest.approx(theirs["loss"], rel=1e-5)
        assert ours["grad_norm"] == pytest.approx(theirs["grad_norm"], rel=1e-4)
    assert_same_training(reference, apart)

    # Exactly the context, the tokens, their gradients, the objectives' values and the
    # EMA copy's target tokens crossed — byte for byte; no frame ever did.
    rows, dim, slots, size = batch["text"].shape[0], cfg.model_dim, cfg.num_object_slots, 4
    tokens = dim + 2 * slots * dim                       # latent, slots_last, slots_mean
    assert ours["split_vision_bytes_out"] == size * WINDOWS * rows * (dim + tokens)
    assert ours["split_vision_bytes_in"] == size * (
        WINDOWS * rows * (tokens + slots + cfg.identity_dim)   # + instability, identity
        + WINDOWS * 4                                          # four objectives' values
        + WINDOWS * rows * slots * dim)                        # target slots, every window's
    # Waits are measured on both sides.
    assert ours["split_vision_core_wait"] >= 0 and ours["split_vision_host_busy"] > 0
    regions.close()


def test_both_senses_on_two_hosts_and_a_speech_step_on_hearing(cluster):
    cfg = tiny()
    cluster.spawn("pc32")
    cluster.spawn("pc16")
    regions = cluster.regions(cfg, {"vision": "pc32", "hearing": "pc16"})
    apart = trainer_for(cfg, regions)
    reference = detached_reference(cfg, ["visual_cortex", "auditory_cortex"])
    batch = next(media_batches(cfg, cluster.video))
    assert apart.step("media", batch)["loss"] == pytest.approx(
        reference.step("media", batch)["loss"], rel=1e-5)
    speech = next(iter(DataLoader(SpeechCorpusDataset(cluster.speech, cfg), batch_size=2,
                                  collate_fn=SpeechCorpusDataset.collate)))
    ours, theirs = apart.step("speech", speech), reference.step("speech", speech)
    assert ours["ctc"] == pytest.approx(theirs["ctc"], rel=1e-5)
    assert ours["grad_norm"] == pytest.approx(theirs["grad_norm"], rel=1e-4)
    assert_same_training(reference, apart)
    regions.close()


def test_a_host_whose_corpus_copy_differs_stops_the_step(cluster, tmp_path):
    """A file of the same name but different content is refused, not trained on."""
    cfg = tiny()
    other = tmp_path / "different"
    other.mkdir()
    (other / cluster.video.name).write_bytes(cluster.video.read_bytes()[:-1000])
    cluster.spawn("pc32", media=other)
    regions = cluster.regions(cfg, {"vision": "pc32"})
    trainer = trainer_for(cfg, regions)
    with pytest.raises(RegionError, match="not the same file"):
        trainer.step("media", next(media_batches(cfg, cluster.video)))
    regions.close()


# ------------------------------------------------------------------ checkpoints
def test_a_checkpoint_assembles_loads_on_one_machine_and_resumes_split(cluster, tmp_path):
    cfg = tiny()
    cluster.spawn("pc32")
    regions = cluster.regions(cfg, {"vision": "pc32"})
    apart = trainer_for(cfg, regions)
    batches = media_batches(cfg, cluster.video)
    for _ in range(2):
        apart.step("media", next(batches))
    path = tmp_path / "brain.pt"
    assert apart.save(path)["saved"]
    trained = whole_brain(apart)

    # The host kept its own copy of its sense at the same step.
    own = torch.load(cluster.folder / "work-pc32" / "region-visual_cortex.pt",
                     weights_only=True)
    assert own["steps"] == apart.steps == 2

    # One machine: everything loads, nothing is "incompatible", and it trains.
    single = trainer_for(cfg)
    single.load(path)
    assert_same_brain(trained, whole_brain(single))
    assert single.steps == 2
    assert len(single.optimizer.state_dict()["state"]) == len(
        torch.load(path, weights_only=False)["optimizer"]["state"])

    # Split again, from the file: the sense's part goes to its host.
    regions_again = cluster.regions(cfg, {"vision": "pc32"})
    resumed = trainer_for(cfg, regions_again)
    resumed.load(path)
    assert_same_brain(trained, whole_brain(resumed))
    for name, value in moments(single).items():
        assert torch.equal(value, moments(resumed)[name]), name

    # And the next step is the same on one machine (context detached) and split.
    single_detached = detached_reference(cfg, ["visual_cortex"])
    single_detached.load(path)
    batch = next(batches)
    assert resumed.step("media", batch)["loss"] == pytest.approx(
        single_detached.step("media", batch)["loss"], rel=1e-5)
    assert_same_training(single_detached, resumed)
    regions.close()
    regions_again.close()


# ---------------------------------------------------------------------- failure
def test_a_host_that_vanishes_pauses_training_until_it_returns(cluster, tmp_path):
    cfg = tiny()
    process = cluster.spawn("pc32")
    said = []
    regions = cluster.regions(cfg, {"vision": "pc32"}, log=said.append)
    trainer = trainer_for(cfg, regions)
    batches = media_batches(cfg, cluster.video)
    trainer.step("media", next(batches))
    trainer.save(tmp_path / "brain.pt")
    trainer.step("media", next(batches))

    process.send_signal(signal.SIGKILL)          # the device loses power
    process.wait(10)
    finished = {}
    worker = threading.Thread(
        target=lambda: finished.update(trainer.step("media", next(batches))), daemon=True)
    worker.start()
    time.sleep(3.0)
    assert worker.is_alive() and not finished, "training must not go on without vision"
    paused = [line for line in said if "paused" in line]
    assert len(paused) == 1 and "vision" in paused[0]       # said once

    cluster.spawn("pc32")                        # it comes back (state lost with it)
    worker.join(120)
    assert finished and finished["loss"] > 0
    assert trainer.steps == 3
    back = [line for line in said if "is back" in line]
    assert len(back) == 1 and "step 1" in back[0]          # from its last save
    assert regions.handles["visual_cortex"].steps == 3
    regions.close()


def test_fallback_local_moves_the_sense_back_at_a_smaller_batch(cluster, tmp_path):
    cfg = tiny()
    process = cluster.spawn("pc32")
    said = []
    regions = cluster.regions(cfg, {"vision": "pc32"}, on_lost="local", log=said.append)
    trainer = trainer_for(cfg, regions)
    batches = media_batches(cfg, cluster.video, rows=2)
    trainer.step("media", next(batches))
    trainer.save(tmp_path / "brain.pt")

    process.send_signal(signal.SIGKILL)
    process.wait(10)
    metrics = trainer.step("media", next(batches))
    assert any("--fallback-local" in line for line in said)
    from brain.regions import VisualCortex

    assert isinstance(trainer.model.visual_cortex, VisualCortex)
    assert trainer.regions is None                 # nothing is trained elsewhere now
    assert trainer.media_rows == 1                 # half the batch: no estimate given
    assert trainer.steps == 3 and metrics["loss"] > 0    # two steps of one row each
    # The sense came back from its state at the save, with its optimizer moments.
    assert "visual_cortex.patch_embed.weight" in dict(trainer.model.named_parameters())
    assert any(id(p) in {id(q) for q in trainer.model.visual_cortex.parameters()}
               for p in trainer.optimizer.state)
    path = tmp_path / "after.pt"
    assert trainer.save(path)["saved"]
    single = trainer_for(cfg)
    single.load(path)
    assert_same_brain(whole_brain(trainer), whole_brain(single))


def test_a_blip_keeps_the_sense_where_it_is(cluster):
    """A host whose process outlived the connection still holds its sense at the same
    step: it carries on with nothing re-sent."""
    cfg = tiny()
    host = RegionHost(cluster.pair("pc32"), media=cluster.media_copy,
                      coordinator=("127.0.0.1", cluster.server.port), device="cpu",
                      workdir=cluster.folder / "work-thread", backoff=(0.1, 0.2),
                      gpu_probe=False, log=lambda _: None).start()
    try:
        said = []
        regions = cluster.regions(cfg, {"vision": "pc32"}, log=said.append)
        trainer = trainer_for(cfg, regions)
        batches = media_batches(cfg, cluster.video)
        trainer.step("media", next(batches))
        runner = host.runner
        host.drop_connection()
        trainer.step("media", next(batches))
        # The host applies its own optimizer step after the gradients reach it, which
        # can be a moment after the coordinator's step returns: wait for it, briefly.
        deadline = time.monotonic() + 10
        while runner.steps < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert host.runner is runner and runner.steps == 2
        assert any("training resumes" in line for line in said)
        assert regions.handles["visual_cortex"].kept
        regions.close()
    finally:
        host.stop()


# ----------------------------------------------------------------------- the door
def test_only_an_enrolled_device_reaches_the_region_port(cluster):
    address = ("127.0.0.1", cluster.server.port)
    code = cluster.pair("pc32")
    from brain.distributed.devices import JoinCode

    join = JoinCode.decode(code)
    # Plain TCP: the handshake never completes, and the port says nothing of its own.
    with socket.create_connection(address, timeout=5) as raw:
        raw.sendall(b"GET / HTTP/1.0\r\n\r\n")
        raw.settimeout(5)
        try:
            answer = raw.recv(4096)
        except (ConnectionError, OSError):
            answer = b""
        assert b"HTTP" not in answer and b"region" not in answer
    assert wait_for(lambda: cluster.server.refused >= 1, 5)
    # A wrong key fails the handshake.
    with pytest.raises((ssl.SSLError, OSError)):
        transport.connect(address, join.device_id, b"x" * 32, timeout=5).recv(timeout=5)
    # The right key but claiming another device in the hello: dropped.
    connection = transport.connect(address, join.device_id, join.secret, timeout=5)
    connection.send("region_hello", device="0" * 16, version=PROTOCOL, capabilities={})
    with pytest.raises((ConnectionError, OSError, transport.ProtocolError)):
        connection.recv(timeout=5)
    assert not cluster.server.sessions
    # Revoked: refused.
    cluster.registry.revoke("pc32")
    with pytest.raises((ssl.SSLError, OSError)):
        transport.connect(address, join.device_id, join.secret, timeout=5).recv(timeout=5)
    assert wait_for(lambda: cluster.server.refused >= 4, 5)


# ------------------------------------------------------------------ entry points
TINY_SETS = ["model_dim=64", "transformer_heads=4", "memory_dim=96", "transformer_layers=1",
             "frame_encoder_layers=1", "temporal_encoder_layers=1", "auditory_layers=1",
             "text_encoder_layers=1", "language_production_layers=1", "narrative_layers=1",
             "video_frames=2", "num_object_slots=3", "image_size=32", "text_tokens=32",
             f"sequence_length={WINDOWS}", "param_dtype=fp32", "negative_queue_size=64"]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_train_py_split_plans_trains_and_assembles(tmp_path, video_file):
    corpora = tmp_path / "corpora" / "video"
    corpora.mkdir(parents=True)
    copy = tmp_path / "host-copy"
    copy.mkdir()
    for path in video_file.parent.iterdir():
        shutil.copy(path, corpora / path.name)
        shutil.copy(path, copy / path.name)
    port = free_port()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT),
               BRAIN_DEVICES=str(tmp_path / "brain" / "devices.json"))
    registry = Registry(tmp_path / "brain" / "devices.json")
    code = registry.join_code(registry.add("pc32"), f"127.0.0.1:{port}")
    host = subprocess.Popen(
        [sys.executable, "-m", "brain.regionparallel", "host", "--join", code,
         "--coordinator", f"127.0.0.1:{port}", "--media", str(copy), "--device", "cpu",
         "--workdir", str(tmp_path / "work")],
        env=env, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        sets = [arg for item in TINY_SETS for arg in ("--set", item)]
        run = subprocess.run(
            [sys.executable, "train.py", str(tmp_path / "corpora"), "--split",
             "--place", "vision=pc32", "--region-port", str(port), "--wait-hosts", "60",
             "--device", "cpu", "--teacher", "none", "--batch-size", "2", "--workers", "0",
             "--max-steps", "2", "--log-every", "1",
             "--checkpoint", str(tmp_path / "ck" / "brain.pt"), *sets],
            env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    finally:
        host.kill()
        host.wait(10)
    out = run.stdout + run.stderr
    assert run.returncode == 0, out[-3000:]
    assert "the core stays here" in out and "vision          → pc32 (owner's --place)" in out
    assert "hearing         → this machine" in out
    assert out.count("split_vision_core_wait=") == 2
    checkpoint = torch.load(tmp_path / "ck" / "brain.pt", weights_only=False)
    assert checkpoint["steps"] == 2
    assert any(k.startswith("visual_cortex.") for k in checkpoint["model"])
    assert any(k.startswith("modules_.visual_cortex.") for k in checkpoint["target"])
    assert torch.load(tmp_path / "work" / "region-visual_cortex.pt",
                      weights_only=True)["steps"] == 2


def test_preflight_reports_the_plan_from_what_devices_measured(tmp_path, monkeypatch):
    import json

    from brain.regionparallel.launch import preflight_plan

    monkeypatch.setenv("BRAIN_DEVICES", str(tmp_path / "devices.json"))
    gib = 1 << 30
    status = {"devices": [
        {"name": "pc32", "connected": True, "available": True, "limits": {"gpu": True},
         "capabilities": {"cpu_cores": 16, "memory": {"total": 64 * gib},
                          "gpus": [{"name": "a GPU", "memory": 32 * gib}]}},
        {"name": "phone", "connected": True, "available": True, "limits": {},
         "capabilities": {"cpu_cores": 8, "android": True, "gpus": []}},
    ]}
    path = tmp_path / "status.json"
    path.write_text(json.dumps(status))
    lines = preflight_plan(tiny(), batch=2, status_path=path)
    text = "\n".join(lines)
    assert "the core stays here" in text
    assert "vision          → pc32" in text           # the only part with a lent GPU
    assert "hearing         → this machine" in text    # one sense per part
    lines = preflight_plan(tiny(), batch=2, status_path=path, overrides=["vision=local"])
    assert "vision          → this machine (owner's --place)" in "\n".join(lines)
