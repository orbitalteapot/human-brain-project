"""Voice prints from a borrowed speaker model: served like the senses, used by the people
memory, measured honestly.

A tiny randomly initialised WavLM x-vector model built from a ``transformers`` config
stands in for ``microsoft/wavlm-base-plus-sv`` (nothing is downloaded): it carries the
real code path — on a feature host, through the conversation's listener, into the
people memory, through enrolment — and, being random, recognises no one, which the
memory must answer with "not sure", never with a name. The decision rules themselves
(prints averaged over meetings, thresholds per person and per number of people known,
the made-up-voice floor) are checked on embeddings drawn at the model's published error
rate (``brain/eval/voices.PublishedEmbeddings``).
"""

from __future__ import annotations

import dataclasses
import os
import socket
import ssl
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from brain.config import Config
from brain.eval import voices
from brain.memory import voiceprint
from brain.memory.people import PeopleMemory
from brain.memory.recollection import LifeMemory
from brain.memory.voiceprint import (
    Print, PrintCalibration, VoiceListener, cue_for, embed_with,
)
from brain.regions import frozen
from brain.regions.sources import LocalFeatures

ROOT = Path(__file__).resolve().parent.parent
SPEC = frozen.speaker_stand_in_spec()


@pytest.fixture(scope="module")
def stand_in():
    return frozen.build_encoder(SPEC)


def _speakers(seed: int = 0):
    rng = np.random.default_rng(seed)
    low = voices.Speaker(f0=105, scale=0.92, tilt=1.3, breath=0.04, jitter=0.01, swing=0.1,
                         bandwidth=1.0, f3=0.02, rate=4.0)
    high = voices.Speaker(f0=215, scale=1.15, tilt=1.2, breath=0.05, jitter=0.01, swing=0.12,
                          bandwidth=1.1, f3=-0.03, rate=4.5)
    return rng, low, high


# ------------------------------------------------------------------ the model, frozen
def test_the_speaker_model_is_a_frozen_raw_only_encoder_fingerprinted_like_the_others(stand_in):
    audio = torch.from_numpy(np.stack([voices.utterance(_speakers()[1], np.random.default_rng(i),
                                                        seconds=2.0) for i in range(2)]))
    out = stand_in(audio)["embedding"]
    assert out.shape == (2, 16) and out.dtype == torch.float32
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert not any(p.requires_grad for p in stand_in.model.parameters())
    assert stand_in.raw_only and frozen.raw_only(SPEC) and not frozen.raw_only(frozen.stand_in_specs()["vision"])

    # One function everywhere: the same spec builds the same weights; another seed does not.
    again = frozen.build_encoder(SPEC)
    assert again.digest() == stand_in.digest() and torch.equal(again(audio)["embedding"], out)
    assert frozen.build_encoder(frozen.speaker_stand_in_spec(seed=1)).digest() != stand_in.digest()
    # A GPU host holds it in fp16, a CPU in fp32: one fingerprint (prints are keyed by it).
    half = frozen.SpeakerEncoder(again.model.float(), SPEC, "cpu", torch.float16)
    assert half.digest() == stand_in.digest()

    # The owner's model, as specs and placement see it before any host has loaded it.
    real = frozen.speaker_spec(Config().speaker_encoder)
    assert real == {"kind": "wavlm-sv", "name": "microsoft/wavlm-base-plus-sv"}
    assert frozen.feature_width(real) == 512 and frozen.spec_parameters(real) == 101_100_000
    assert frozen.speaker_spec("off") is None and frozen.speaker_spec("") is None
    assert frozen.speaker_spec("stand-in:8:2")["stand_in"]["xvector_output_dim"] == 8
    # Asked for by a conversation only when the brain has ears.
    assert set(frozen.voice_specs(Config())) == {"speaker"}
    assert frozen.voice_specs(dataclasses.replace(Config(), speaker_encoder="")) == {}
    assert frozen.voice_specs(dataclasses.replace(Config(), modalities=("text", "vision"))) == {}


def test_a_media_batch_never_asks_for_the_speaker_model():
    from types import SimpleNamespace

    from brain.regionparallel.features import FeaturePool, WindowId

    server = SimpleNamespace(_cond=__import__("threading").Condition(), sessions={})
    specs = {"vision": frozen.stand_in_specs(image_size=28)["vision"], "speaker": SPEC}
    pool = FeaturePool(server, specs, Path("."), Config(), log=lambda _: None)
    ticket = pool.submit_ids([[WindowId("film.mp4", 10, i) for i in range(3)]])
    assert ticket.shards and {s.encoder for s in ticket.shards} == {"vision"}


# ------------------------------------------------------------------ through a feature host
@pytest.fixture
def hosts(tmp_path, video_file):
    if not getattr(ssl, "HAS_PSK", False):
        pytest.skip("TLS-PSK needs Python 3.13+")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_feature_servers import Hosts

    made = Hosts(tmp_path, video_file)
    yield made
    made.close()


def _spawn_without_corpus(hosts, name: str) -> None:
    """A host started with no media corpus: it serves raw-only encoders all the same."""
    code = hosts.registry.join_code(hosts.registry.add(name), f"127.0.0.1:{hosts.server.port}")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    hosts.processes[name] = subprocess.Popen(
        [sys.executable, "-m", "brain.regionparallel", "host", "--join", code,
         "--coordinator", f"127.0.0.1:{hosts.server.port}", "--device", "cpu",
         "--workdir", str(hosts.folder / f"work-{name}")],
        env=env, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_a_voice_is_embedded_by_a_feature_host_exactly_as_here(hosts, stand_in):
    from brain.regionparallel.features import FeaturePool
    from brain.regions.sources import HostFeatures

    pool = FeaturePool(hosts.server, {"speaker": SPEC}, hosts.video, Config(),
                       log=hosts.said.append).start()
    try:
        source = HostFeatures(pool, log=hosts.said.append)
        said = []
        listener = VoiceListener(log=said.append)
        listener.attach(source)
        rng, low, _ = _speakers()
        utterance = voices.utterance(low, rng)
        assert listener.embed(utterance) is None, "no host yet: nothing, and said"
        assert len(said) == 1 and "signature" in said[0]

        before = frozen.constructed()
        _spawn_without_corpus(hosts, "bare")
        assert hosts.serving(pool, 1)
        cue, embedding = listener.embed(utterance)
        assert frozen.constructed() == before, "the coordinator built the speaker model"
        local = embed_with(stand_in, utterance)
        assert cue == local[0] == cue_for(stand_in.digest())
        assert np.allclose(embedding, local[1], atol=1e-5), "the host's function is this one"
        assert len(said) == 2 and "served again" in said[1]
        assert pool.refused.get("bare/speaker") is None
    finally:
        pool.stop()


# ------------------------------------------------------------------ the fallback
def test_with_no_model_served_a_voice_is_known_by_its_signature_said_once(tmp_path, stand_in):
    class Holder:                                       # a Brain, as far as listening goes
        feature_source = None

    said = []
    life = LifeMemory(tmp_path / "memory", block=256, lists=16)
    life.voices = VoiceListener(log=said.append)
    holder = Holder()
    life.voices.attach(holder)
    rng, low, high = _speakers()
    life.heard("Marit", "I'm Marit.", waveform=voices.utterance(low, rng))
    life.heard("", "Hello again.", waveform=voices.utterance(low, rng))
    assert len(said) == 1 and "no machine serves" in said[0], "said once, not every time"
    record = life.people.by_name("Marit")
    assert "voice" in life.people.banks[record.pid] and not life.people.prints.prints

    # The model comes (here: this machine, as --encode-on-coordinator would allow).
    holder.feature_source = LocalFeatures({"speaker": SPEC}, "cpu")
    life.heard("Marit", "Me again.", waveform=voices.utterance(low, rng))
    assert len(said) == 2 and "served again" in said[1]
    cue = cue_for(stand_in.digest())
    assert life.people.prints.has(cue, record.pid), "her print starts the moment it is served"
    holder.feature_source = None                        # and goes
    life.heard("", "Bye.", waveform=voices.utterance(high, rng))
    assert len(said) == 3
    life.close()


def test_a_model_that_cannot_load_falls_back_and_is_not_retried_every_utterance(monkeypatch):
    said = []
    listener = VoiceListener(log=said.append)
    source = LocalFeatures({"speaker": frozen.speaker_spec("microsoft/wavlm-base-plus-sv")}, "cpu")
    listener.attach(source)
    built = []
    real = frozen.build_encoder
    monkeypatch.setattr("brain.regions.frozen.build_encoder",
                        lambda spec, device="cpu": built.append(1) or real(spec, device))
    rng, low, _ = _speakers()
    for _ in range(3):
        cues = listener.cues(voices.utterance(low, rng))
        assert set(cues) == {"voice"}
    assert len(built) == 1 and len(said) == 1 and "cache" in said[0]


# ------------------------------------------------------------------ prints and thresholds
def test_a_print_is_its_meetings_averaged_each_meeting_its_utterances_averaged():
    a, b, c = np.eye(3, dtype=np.float32)
    found = Print.first(a, 0.0)
    found.add(a, 10.0)                                   # the same meeting
    found.add(b, 20.0)                                   # still the same (within the gap)
    assert found.counts.tolist() == [3.0] and len(found.meetings) == 1
    found.add(c, 20.0 + 2 * voiceprint.MEETING_GAP)      # a new meeting
    assert found.counts.tolist() == [3.0, 1.0]
    # Meetings weigh alike: the long first one does not outweigh the second.
    first = voiceprint.unit(found.meetings[0])
    assert np.allclose(found.vector, voiceprint.unit(first + c), atol=1e-6)


def test_thresholds_rise_with_people_known_and_with_how_close_others_come():
    calibration = PrintCalibration()
    bars = [calibration.threshold("P1", n) for n in (1, 2, 8, 64)]
    assert bars == sorted(bars) and bars[-1] > bars[0] + 0.03, "more people, a higher bar"

    rng = np.random.default_rng(0)
    for _ in range(40):                     # others come close to P1 (a sibling), not to P2
        calibration.record("P3", 0.9, {"P1": float(rng.normal(0.86, 0.02)),
                                       "P2": float(rng.normal(0.70, 0.02))})
    assert calibration.threshold("P1", 3) > calibration.threshold("P2", 3) + 0.05
    # A steady voice is worth more evidence per point of cosine than a variable one.
    for _ in range(30):
        calibration.record("P1", float(rng.normal(0.95, 0.005)))
        calibration.record("P2", float(rng.normal(0.95, 0.05)))
    assert calibration.width("P1") < calibration.width("P2")

    # The made-up-voice floor is one-sided: high scores raise the bar, low ones never lower it.
    before = calibration.threshold("P2", 3)
    calibration.record_floor("P2", [0.2, 0.25, 0.3, 0.22])
    assert calibration.threshold("P2", 3) == pytest.approx(before)
    calibration.record_floor("P4", [0.99, 0.995, 0.993])
    assert calibration.threshold("P4", 3) > 0.99

    again = PrintCalibration.from_state(calibration.state())
    for pid in ("P1", "P2", "P4"):
        assert again.threshold(pid, 3) == pytest.approx(calibration.threshold(pid, 3), abs=1e-4)


def test_not_sure_is_unknown_and_a_print_decides_over_the_signature():
    memory = PeopleMemory()
    cue = "speaker:test"
    a, b = np.zeros(8, np.float32), np.zeros(8, np.float32)
    a[0], b[0], b[1] = 1.0, 0.9, np.sqrt(1 - 0.81)          # two voices, cosine 0.9 apart
    rng, low, high = _speakers()
    from brain.memory.voice import signature

    marit = memory.perceive({cue: a, "voice": signature(voices.utterance(low, rng))}, name="Marit", when=0.0)
    tobias = memory.perceive({cue: b}, name="Tobias", when=10.0)
    assert memory.prints.has(cue, marit.person.pid) and memory.prints.has(cue, tobias.person.pid)
    assert memory.identify({cue: a}).person.pid == marit.person.pid
    # Exactly between the two, above both bars: the other fits as well — not sure, nobody.
    halfway = memory.identify({cue: voiceprint.unit(a + b)})
    assert halfway.person is None and halfway.margin < memory.margin
    assert min(halfway.cues.values()) > memory.prints.threshold(cue, marit.person.pid)
    # Far from both: below every threshold — nobody.
    far = np.zeros(8, np.float32)
    far[5] = 1.0
    assert memory.identify({cue: far}).person is None
    # Her signature would say Marit; her print says a stranger: the print decides.
    found = memory.identify({cue: far, "voice": signature(voices.utterance(low, rng))})
    assert found.person is None and "voice" not in found.cues


def test_at_published_accuracy_the_memory_knows_people_and_refuses_strangers():
    from brain.eval.memory import owner_day_zero, recognition

    published = recognition(people=6, strangers=12, lookalikes=0, seed=3, voice="published")
    signature = recognition(people=6, strangers=12, lookalikes=0, seed=3, voice="signature")
    assert published["stranger_false_alarm"] <= 0.1 and published["wrong_merge_rate"] == 0.0
    assert published["hit_rate"] >= 0.5
    assert published["stranger_false_alarm"] < signature["stranger_false_alarm"] or \
        published["hit_rate"] > signature["hit_rate"]
    frozen_ = recognition(people=6, strangers=12, lookalikes=0, seed=3, voice="published", frozen=True)
    assert frozen_["calibrated_on"] == [0, 0]
    owner = owner_day_zero(trials=6, seed=4, voice="published")
    assert owner["owner_recognised_by_voice_on_day_0"] >= 0.8 and owner["stranger_taken_for_owner"] <= 0.1


def test_the_battery_runs_the_speaker_model_path_and_a_random_model_names_no_one(stand_in):
    from brain.eval.memory import battery_lines, owner_day_zero, recognition

    rec = recognition(people=3, strangers=3, lookalikes=3, seed=3, voice="model", encoder=stand_in)
    assert "stand-in" in rec["made_by"] and rec["calibrated_on"][1] > 0
    assert rec["hit_rate"] == 0.0 and rec["wrong_merge_rate"] == 0.0
    assert rec["stranger_false_alarm"] == 0.0 and rec["lookalike_false_alarm"] == 0.0
    owner = owner_day_zero(trials=2, seed=4, voice="model", encoder=stand_in)
    assert owner["stranger_taken_for_owner"] == 0.0, "the made-up-voice floor: not sure of everyone"
    lines = "\n".join(battery_lines({"recognition_speaker_model": rec,
                                     "owner_day_zero_speaker_model": owner}))
    assert "RANDOM stand-in" in lines and "plumbing" in lines


# ------------------------------------------------------------------ enrolment, and disk
def _write_wav(path: Path, audio: np.ndarray, rate: int = 16_000) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def _enrol():
    import importlib.util

    spec = importlib.util.spec_from_file_location("enrol_owner", ROOT / "scripts" / "enrol_owner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_enrolment_records_the_owners_print_through_the_model(tmp_path, stand_in, monkeypatch, capsys):
    monkeypatch.setenv("BRAIN_DEVICES", str(tmp_path / "devices.json"))      # none enrolled
    rng, low, _ = _speakers()
    _write_wav(tmp_path / "owner.wav", np.concatenate([voices.utterance(low, rng) for _ in range(5)]))
    state = tmp_path / "checkpoints" / "mind.state"
    enrol = _enrol()
    assert enrol(["--name", "Alex", "--voice", str(tmp_path / "owner.wav"), "--state", str(state),
                  "--voice-model", "stand-in", "--encode-on-coordinator"]) == 0
    out = capsys.readouterr().out
    cue = cue_for(stand_in.digest())
    assert f"fingerprint {stand_in.digest()}" in out and "this machine" in out

    life = LifeMemory(state.parent / "memory", block=256, lists=16)
    owner = life.people.owner
    found = life.people.prints.prints[cue][owner.pid]
    assert found.counts.sum() >= 4 and len(found.counts) == 1, "one sitting, every piece"
    calibration = life.people.prints.calibration[cue]
    assert len(calibration.floor[owner.pid]) == 12, "the made-up voices' floor was kept"
    assert len(calibration.mine[owner.pid]) >= 3 and not calibration.genuine
    assert "voice" in life.people.banks[owner.pid], "the signature is kept beside the print"
    life.close()

    # Without a host and without the flag: no print, and it says why.
    other = tmp_path / "other" / "mind.state"
    assert enrol(["--name", "Alex", "--voice", str(tmp_path / "owner.wav"), "--state", str(other),
                  "--voice-model", "stand-in"]) == 0
    out = capsys.readouterr().out
    assert "voice print: none" in out and "python -m brain.regionparallel host" in out
    assert not PeopleMemory.load(other.parent / "memory" / "people").prints.prints
    # Through ./hbp enrol, in the life's container: what to do is ./hbp's.
    monkeypatch.setenv("HBP_CONTAINER", "1")
    third = tmp_path / "third" / "mind.state"
    assert enrol(["--name", "Alex", "--voice", str(tmp_path / "owner.wav"), "--state", str(third),
                  "--voice-model", "stand-in"]) == 0
    out = capsys.readouterr().out
    assert "`./hbp pair gpu-pc`" in out and "`./hbp enrol` again" in out and "regionparallel" not in out


def test_prints_survive_a_restart_and_follow_a_merge(tmp_path):
    cue = "speaker:test"
    memory = PeopleMemory(tmp_path)
    rng = np.random.default_rng(0)
    base = voiceprint.unit(rng.normal(size=16))
    marit = memory.perceive({cue: base}, name="Marit", when=0.0).person
    split = memory._new(5.0)                             # met unnamed, a split
    memory._learn(split, {cue: base + 0.01 * rng.normal(size=16)}, "", False, when=5000.0)
    memory.prints.calibration_for(cue).record(marit.pid, 0.9, {split.pid: 0.5})
    memory.save()
    loaded = PeopleMemory.load(tmp_path)
    assert np.allclose(loaded.prints.vector(cue, marit.pid), memory.prints.vector(cue, marit.pid))
    assert loaded.prints.prints[cue][split.pid].last == 5000.0
    assert loaded.prints.threshold(cue, marit.pid) == pytest.approx(memory.prints.threshold(cue, marit.pid))
    loaded.heard(split.pid, "Oh, it's Marit.", when=6000.0)          # the name: one person
    assert split.pid not in loaded.people and not loaded.prints.has(cue, split.pid)
    assert loaded.prints.prints[cue][marit.pid].counts.tolist() == [1.0, 1.0]


# ------------------------------------------------------------------ isolation
def test_nothing_leaves_the_machine_with_a_speaker_model(tmp_path, stand_in, monkeypatch):
    import huggingface_hub  # noqa: F401 — imported before the network goes
    from huggingface_hub import constants
    from transformers import AutoFeatureExtractor, WavLMForXVector  # noqa: F401

    calls = []

    def refused(*args, **kwargs):
        calls.append(args)
        raise AssertionError("tried to open a network connection")

    monkeypatch.setattr(socket, "socket", refused)
    monkeypatch.setattr(socket, "create_connection", refused)
    monkeypatch.setattr(socket, "getaddrinfo", refused)
    # The whole test run is offline (tests/conftest.py); here the hub is put online again,
    # so that it is the speaker model's own load that goes offline, and only while loading.
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    # The real model, not fetched: refused from the cache alone, with no attempt to ask
    # the Hub (``local_files_only`` alone would still ask it for a registry).
    with pytest.raises(frozen.SpeakerNotFetched):
        frozen.build_encoder(frozen.speaker_spec("microsoft/wavlm-base-plus-sv"))
    assert not calls and constants.HF_HUB_OFFLINE is False, "offline only while loading"

    life = LifeMemory(tmp_path / "memory", block=256, lists=16)
    life.voices.log = lambda _: None
    life.voices.attach(LocalFeatures({"speaker": SPEC}, "cpu"))
    rng, low, _ = _speakers()
    life.people.enrol_owner("Alex", [(np.concatenate([voices.utterance(low, rng) for _ in range(3)]), 16_000)],
                            embed=life.voices.embed)
    life.heard("", "Hello!", waveform=voices.utterance(low, rng))
    life.close()
    assert not calls
    with np.load(tmp_path / "memory" / "people" / "views.npz") as views:
        prints = [views[k] for k in views.files if "__print=speaker:" in k]
    assert prints and all(p.shape[1] == 16 for p in prints), "a print is 16 numbers here (512 real), never audio"
